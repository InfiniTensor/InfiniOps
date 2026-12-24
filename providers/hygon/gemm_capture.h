#pragma once
#include <infini/ops/contracts/gemm.h>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace infini::ops::hygon::capture {
namespace rt = infini::rt::runtime;
using Gemm = contracts::Gemm;

#ifdef INFINI_HYGON_NATIVE_HIP
using Handle = hipblasHandle_t;
using Status = hipStreamCaptureStatus;
constexpr auto stream_id = hipStreamGetId;
constexpr auto capture_status = hipStreamIsCapturing;
constexpr auto active = hipStreamCaptureStatusActive;
constexpr auto none = hipStreamCaptureStatusNone;
constexpr auto create = hipblasCreate;
constexpr auto destroy = hipblasDestroy;
constexpr auto bind = hipblasSetStream;
constexpr auto scratch = hipblasSetWorkspace;
constexpr auto get_device = hipGetDevice;
#else
using Handle = cublasHandle_t;
using Status = cudaStreamCaptureStatus;
constexpr auto stream_id = cudaStreamGetId;
constexpr auto capture_status = cudaStreamIsCapturing;
constexpr auto active = cudaStreamCaptureStatusActive;
constexpr auto none = cudaStreamCaptureStatusNone;
constexpr auto create = cublasCreate;
constexpr auto destroy = cublasDestroy;
constexpr auto bind = cublasSetStream;
constexpr auto scratch = cublasSetWorkspace;
constexpr auto get_device = cudaGetDevice;
#endif

// Qualified on DTK 26.04 gfx936 only. The leading dimension of a row vector
// matters to BLAS even though a singleton dimension is contiguous for PyTorch.
inline bool qualified(const Gemm::Args &a, const Gemm::Attrs &attrs) {
  if (attrs.allow_reduced_precision_reduction || !attrs.allow_split_k)
    return false;
  if (attrs.trans_a.value_or(false) || attrs.trans_b.value_or(false) ||
      attrs.alpha.value_or(1.f) != 1.f || attrs.full_fp32 ||
      a.a.ndim() != 2 || a.b.ndim() != 2 || a.y.ndim() != 2 ||
      a.a.dtype() != DataType::kBFloat16 || a.b.dtype() != a.a.dtype() ||
      a.y.dtype() != a.a.dtype() || !a.a.size(0) || a.a.size(0) > 4)
    return false;
  const auto k = a.b.size(0), n = a.b.size(1);
  const auto leading = static_cast<Tensor::Stride>(k);
  return a.a.stride(0) == leading && a.a.stride(1) == 1 &&
         a.b.stride(0) == 1 && a.b.stride(1) == leading &&
         a.y.stride(0) == static_cast<Tensor::Stride>(n) && a.y.stride(1) == 1 &&
         ((k == 5120 && (n == 7168 || n == 5120 || n == 34816 || n == 151936)) ||
          (k == 17408 && n == 5120));
}

// Only the recording provider constructs Bindings. Plans in a single recording
// may borrow the same graph-owned workspace in stream order. Keep one immutable
// BLAS binding for consecutive users, never a strong thread-local owner.
class Binding {
  static constexpr std::size_t bytes = 4u << 20;
  enum class Phase { Direct, Cold, Warm, Recorded, Failed };
  Phase phase_ = Phase::Direct;
  rt::Stream stream_{};
  unsigned long long id_{};
  rt::GraphContext owner_{};
  int device_ = -1;
  std::shared_ptr<int> thread_;
  bool pooled_ = false;
  const void *left_{}, *right_{}, *out_{};
  bool enabled_ = false;

  static const std::shared_ptr<int> &thread_key() {
    static thread_local const auto key = std::make_shared<int>(0);
    return key;
  }
  static bool live(int device, rt::Stream stream, unsigned long long expected_id,
                   const rt::GraphContext &owner) noexcept {
    int dev = -1;
    unsigned long long id = 0;
    return get_device(&dev) == 0 && dev == device &&
           stream_id(stream, &id) == 0 && id == expected_id &&
           owner.matches(rt::CurrentGraphContext(stream));
  }
  bool live() const noexcept { return live(device_, stream_, id_, owner_); }

  struct GraphHandle {
    const int device;
    const rt::Stream stream;
    const unsigned long long id;
    const rt::GraphContext owner;
    void *const workspace;
    const std::size_t capacity;
    Handle raw{};
    bool accepting = false;
    bool failed = false;

    GraphHandle(const Binding &b, const Context &c)
        : device(b.device_), stream(b.stream_), id(b.id_), owner(b.owner_),
          workspace(c.workspace), capacity(c.workspace_size_in_bytes) {}
    GraphHandle(const GraphHandle &) = delete;

    static void check(const char *operation, int code) {
      if (code != 0)
        throw std::runtime_error(std::string("Hygon GEMM graph ") + operation +
                                 " failed, BLAS status " + std::to_string(code));
    }
    void initialize() {
      Handle created{};
      check("handle creation", static_cast<int>(create(&created)));
      if (!created)
        throw std::runtime_error("Hygon GEMM graph handle null with BLAS status 0");
      raw = created;
      check("stream binding", static_cast<int>(bind(raw, stream)));
      check("workspace binding", static_cast<int>(scratch(raw, workspace, bytes)));
    }
    ~GraphHandle() noexcept {
      if (!raw) return;
      Status status{};
      if (!live(device, stream, id, owner) || capture_status(stream, &status) != 0 ||
          status != none || rt::StreamSynchronize(stream) != rt::kSuccess) {
        std::fputs("Hygon GEMM: unable to retire graph handle safely\n", stderr);
        return;
      }
      const int code = static_cast<int>(destroy(raw));
      if (code)
        std::fprintf(stderr, "Hygon GEMM graph handle destroy failed, BLAS status %d\n", code);
    }
  };
  std::shared_ptr<GraphHandle> handle_;
  inline static thread_local std::weak_ptr<GraphHandle> slot_;

  // Called only on the owner thread, before native capture. A manually supplied
  // workspace does not prove that the recording allocator owns its lifetime.
  std::shared_ptr<GraphHandle> acquire(const Context &c) const {
    auto h = slot_.lock();
    slot_.reset();
    if (pooled_ && c.acquire_workspace && h && h->accepting && !h->failed &&
        h->device == device_ && h->stream == stream_ && h->id == id_ &&
        h->owner.matches(owner_) && h->workspace == c.workspace &&
        h->capacity == c.workspace_size_in_bytes)
      return h;
    h = std::make_shared<GraphHandle>(*this, c);
    h->initialize();
    return h;
  }

  static void validate(const Context &c, const Gemm::Args &a) {
    const auto begin = reinterpret_cast<std::uintptr_t>(c.workspace);
    if (!begin || begin % 256 || c.workspace_size_in_bytes < bytes ||
        begin > UINTPTR_MAX - bytes)
      throw std::invalid_argument("Hygon GEMM needs aligned external graph workspace");
    for (auto *t : {&a.a, &a.b, &a.y}) {
      const auto ptr = reinterpret_cast<std::uintptr_t>(t->data());
      const auto size = t->numel() * t->element_size();
      if (!ptr || ptr > UINTPTR_MAX - size ||
          (ptr < begin + bytes && begin < ptr + size))
        throw std::invalid_argument("Hygon GEMM graph workspace overlaps tensor");
    }
  }

public:
  Binding(const Context &c, const Gemm::Args &a, const Gemm::Attrs &attrs) {
    if (!c.stream || !qualified(a, attrs)) return;
    stream_ = static_cast<rt::Stream>(c.stream);
    owner_ = rt::CurrentGraphContext(stream_);
    device_ = static_cast<int>(c.device.index());
    if (!owner_.valid() || stream_id(stream_, &id_) != 0 || !live()) return;
    thread_ = thread_key();
    pooled_ = !c.workspace && c.acquire_workspace;
    enabled_ = true;
    phase_ = Phase::Cold;
  }
  Binding(const Binding &) = delete;
  Binding &operator=(const Binding &) = delete;
  std::size_t size() const { return enabled_ ? bytes : 0; }
  bool ready() const {
    return phase_ == Phase::Warm && thread_ == thread_key() && !handle_->failed && live();
  }

  template<class Launch>
  bool submit(const Context &c, const Gemm::Args &a, Launch launch) {
    if (phase_ == Phase::Failed)
      throw std::runtime_error("Hygon GEMM graph plan retired after failure");
    const auto stream = static_cast<rt::Stream>(c.stream);
    Status status{};
    if (stream && capture_status(stream, &status) != 0)
      throw std::runtime_error("Hygon GEMM capture query failed");
    const bool recording = stream && status == active;
    if (stream && !recording && status != none)
      throw std::invalid_argument("Hygon GEMM invalid capture state");
    if (!enabled_) {
      if (recording) throw std::invalid_argument("Hygon GEMM not capture qualified");
      return false;
    }
    if (c.device.index() != device_)
      throw std::invalid_argument("Hygon GEMM graph device mismatch");
    validate(c, a);
    if (recording) {
      if (!ready() || stream != stream_ || handle_->workspace != c.workspace ||
          handle_->capacity != c.workspace_size_in_bytes ||
          left_ != a.a.data() || right_ != a.b.data() || out_ != a.y.data())
        throw std::invalid_argument("Hygon GEMM capture requires its warm bindings");
    } else if (phase_ != Phase::Cold || stream != stream_ ||
               thread_ != thread_key() || !live()) {
      // A cached eager plan can legitimately see new storage and leases.
      // Never rebind a graph handle, or reuse a prior capture proof.
      if (thread_ == thread_key()) slot_.reset();
      phase_ = Phase::Direct;
      return false;
    }
    phase_ = Phase::Failed;
    if (!recording) {
      handle_ = acquire(c);
      left_ = a.a.data(); right_ = a.b.data(); out_ = a.y.data();
    } else {
      handle_->accepting = false;
    }
    try {
      launch(handle_->raw);
    } catch (...) {
      handle_->failed = true;
      // Capture is detached by the owner. An eager failure must be drained
      // before Plan::run unwinds and releases the workspace lease.
      if (!recording && rt::StreamSynchronize(stream_) != rt::kSuccess)
        std::terminate();
      throw;
    }
    if (!recording && pooled_ && c.acquire_workspace) {
      handle_->accepting = true;
      slot_ = handle_;
    }
    phase_ = recording ? Phase::Recorded : Phase::Warm;
    return true;
  }
};
} // namespace infini::ops::hygon::capture
