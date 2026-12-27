#include "linked/tvm_ffi/moore/ops/mhc_pre/mate.h"

#include <tvm/ffi/extra/module.h>

#include <cassert>
#include <cstdio>
#include <map>
#include <tuple>

#include "linked/tvm_ffi/moore/mate.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/moore/mhc_pre_norm.h"
#include "native/cuda/moore/runtime_.h"

namespace infini::ops {

namespace {

namespace mate = linked::tvm_ffi::moore;
namespace py = mate::py;

// Borrow caller storage directly, as in the native FlashInfer FFI provider.
// Steady-state calls use only tensor metadata and the borrowed data pointer.
class View {
 public:
  explicit View(const Tensor tensor)
      : shape_(tensor.shape().begin(), tensor.shape().end()),
        strides_(tensor.strides().begin(), tensor.strides().end()),
        view_{
            const_cast<void*>(tensor.data()),
            {kDLExtDev, tensor.device().index()},
            static_cast<int32_t>(shape_.size()),
            {static_cast<uint8_t>(
                 tensor.dtype() == DataType::kBFloat16 ? kDLBfloat : kDLFloat),
             static_cast<uint8_t>(tensor.dtype() == DataType::kBFloat16 ? 16
                                                                        : 32),
             1},
            shape_.data(),
            strides_.data(),
            0} {}

  tvm::ffi::TensorView Get() const { return tvm::ffi::TensorView(&view_); }

 private:
  std::vector<int64_t> shape_;

  std::vector<int64_t> strides_;

  DLTensor view_;
};

void CheckMusa(musaError_t status, const char* operation) {
#ifndef NDEBUG
  if (status != musaSuccess) {
    std::fprintf(stderr, "%s:%d: %s: `%s` failed: %s.\n", __FILE__, __LINE__,
                 __func__, operation, musaGetErrorString(status));
  }
  assert(status == musaSuccess && "MUSA runtime operation failed.");
#endif
  (void)status;
  (void)operation;
}

}  // namespace

struct Operator<MhcPre, Device::Type::kMoore, 16>::MateState {
  explicit MateState(const Tensor input)
      : tokens(input.size(0)),
        hidden(input.size(2)),
        splits(tokens <= 64 ? 32 : 16),
        device(input.device()) {
    bytes = tokens * splits * 25 * sizeof(float);
  }

  ~MateState() {
    if (completed) musaEventDestroy(completed);
  }

  void Prepare(double norm_eps, double hc_eps, int64_t iters, bool normalize) {
    if (prenorm.defined()) return;
    const mate::detail::PythonGilGuard gil;
    const auto package = py::module_::import("mate");
    const auto version =
        py::str(package.attr("__version__")).cast<std::string>();
    assert(version.substr(0, version.find('+')) == "0.2.7" &&
           "MATE mHC provider requires MATE 0.2.7.");
    const auto torch = py::module_::import("torch");
    const auto runtime = py::module_::import("mate.mate_runtime");
    const auto num_mps = runtime.attr("resolve_num_mps")(
        torch.attr("device")("musa", device.index()));
    py::module_::import("tilelang");
    using Kernel =
        std::pair<std::optional<tvm::ffi::Module>, tvm::ffi::Function>;
    if (!normalize) {
      using FuseKey = std::tuple<int, size_t, int, double, double, int64_t>;
      static thread_local std::map<FuseKey, Kernel> fused_kernels;
      const FuseKey key{device.index(), hidden, splits,
                        norm_eps,       hc_eps, iters};
      auto found = fused_kernels.find(key);
      if (found != fused_kernels.end()) {
        fuse_module = found->second.first;
        fuse = found->second.second;
      } else {
        // MATE's num_tokens is dynamic; share compiled code across token
        // shapes.
        const auto tilelang = py::module_::import(
            "mate.hyperconnection_kernels.tilelang.mhc_pre");
        const auto compiled = tilelang
                                  .attr("_tilelang_mhc_pre_big_fuse_kernel")(
                                      hidden, norm_eps, hc_eps, hc_eps, 2.0,
                                      iters, py::arg("n_splits") = splits)
                                  .attr("compile")();
        const auto executable = mate::detail::TileLangModule(compiled);
        fuse_module = mate::detail::RetainModule(executable);
        fuse = (*fuse_module)->GetFunction("main", true).value();
        fused_kernels.emplace(key, Kernel{fuse_module, fuse});
      }
    }
    // Load prenorm after TileLang: its runtime must be present before kernel
    // registration and lazy launch-symbol binding select a MUSA runtime.
    const auto module =
        py::module_::import("mate.jit.gemm.deep_gemm.hyperconnection");
    // For short 4096-wide residuals each split holds 512 elements.
    // Use a wider K tile without changing the 32 partial sums or their order.
    const bool wide_k = tokens <= 32 && hidden == 4096 && splits == 32 &&
                        version.substr(0, version.find('+')) == "0.2.7";
    const auto config =
        wide_k ? module.attr("HcPrenormGemmJitConfig")(32, 32, 64, 3, 2)
               : module.attr("select_hc_prenorm_config")(tokens, 24, splits,
                                                         num_mps);
    const auto spec = module.attr("gen_hyperconnection_spec")(config);
    // Prenorm code is selected by the compiled configuration, not token count.
    using PrenormKey = std::pair<int, std::string>;
    static thread_local std::map<PrenormKey, Kernel> prenorm_kernels;
    const PrenormKey prenorm_key{
        device.index(), py::str(spec.attr("name")).cast<std::string>()};
    const auto loaded = prenorm_kernels.find(prenorm_key);
    if (loaded != prenorm_kernels.end()) {
      prenorm_module = loaded->second.first;
      prenorm = loaded->second.second;
      return;
    }
    const auto executable = spec.attr("build_and_load")();
    prenorm_module = mate::detail::RetainModule(executable);
    prenorm =
        (*prenorm_module)->GetFunction("tf32_hc_prenorm_gemm", true).value();
    prenorm_kernels.emplace(prenorm_key, Kernel{prenorm_module, prenorm});
  }

  size_t tokens;

  size_t hidden;

  size_t bytes;

  int splits;

  Device device;

  std::optional<tvm::ffi::Module> prenorm_module;

  tvm::ffi::Function prenorm;

  std::optional<tvm::ffi::Module> fuse_module;

  tvm::ffi::Function fuse;

  musaEvent_t completed{nullptr};

  std::optional<musaStream_t> last_stream;

  void* default_workspace{nullptr};

  CudaDeviceBuffer<Runtime<Device::Type::kMoore>> buffer;
};

Operator<MhcPre, Device::Type::kMoore, 16>::Operator(
    const Tensor input, const Tensor fn, const Tensor scale, const Tensor base,
    const double norm_eps, const double hc_eps, const int64_t sinkhorn_iters,
    Tensor out, Tensor post, Tensor comb)
    : MhcPre(input, fn, scale, base, norm_eps, hc_eps, sinkhorn_iters, out,
             post, comb),
      state_(std::make_unique<MateState>(input)) {}

Operator<MhcPre, Device::Type::kMoore, 16>::Operator(
    const Tensor input, const Tensor fn, const Tensor scale, const Tensor base,
    const Tensor layer_norm_weight, const double norm_eps, const double hc_eps,
    const int64_t sinkhorn_iters, const float layer_norm_eps, Tensor out,
    Tensor post, Tensor comb)
    : MhcPre(input, fn, scale, base, layer_norm_weight, norm_eps, hc_eps,
             sinkhorn_iters, layer_norm_eps, out, post, comb),
      state_(std::make_unique<MateState>(input)) {
  musaDeviceProp properties;
  CheckMusa(musaGetDeviceProperties(&properties, input.device().index()),
            "MATE mHC device properties");
  assert((input.size(2) + 4 + 32 + 1) * sizeof(float) <=
         properties.sharedMemPerBlock);
}

Operator<MhcPre, Device::Type::kMoore, 16>::Operator(
    const Tensor input, const Tensor fn, const Tensor scale, const Tensor base,
    const Tensor layer_norm_weight, const double norm_eps, const double hc_eps,
    const int64_t sinkhorn_iters, const float layer_norm_eps, Tensor out,
    Tensor post, Tensor comb, Tensor packed, Tensor packed_scales)
    : MhcPre(input, fn, scale, base, layer_norm_weight, norm_eps, hc_eps,
             sinkhorn_iters, layer_norm_eps, out, post, comb, packed,
             packed_scales),
      state_(std::make_unique<MateState>(input)) {}

void Operator<MhcPre, Device::Type::kMoore, 16>::operator()(
    const Tensor input, const Tensor fn, const Tensor scale, const Tensor base,
    const Tensor layer_norm_weight, const double norm_eps, const double hc_eps,
    const int64_t sinkhorn_iters, const float layer_norm_eps, Tensor out,
    Tensor post, Tensor comb, Tensor packed, Tensor packed_scales) const {
  Run(input, fn, scale, base, norm_eps, hc_eps, sinkhorn_iters,
      layer_norm_weight, layer_norm_eps, out, post, comb,
      static_cast<uint8_t*>(packed.data()),
      static_cast<float*>(packed_scales.data()));
}

Operator<MhcPre, Device::Type::kMoore, 16>::~Operator() = default;

size_t Operator<MhcPre, Device::Type::kMoore, 16>::workspace_size_in_bytes()
    const {
  return state_->bytes;
}

void Operator<MhcPre, Device::Type::kMoore, 16>::operator()(
    const Tensor input, const Tensor fn, const Tensor scale, const Tensor base,
    const double norm_eps, const double hc_eps, const int64_t sinkhorn_iters,
    Tensor out, Tensor post, Tensor comb) const {
  Run(input, fn, scale, base, norm_eps, hc_eps, sinkhorn_iters, std::nullopt,
      0.0f, out, post, comb);
}

void Operator<MhcPre, Device::Type::kMoore, 16>::operator()(
    const Tensor input, const Tensor fn, const Tensor scale, const Tensor base,
    const Tensor layer_norm_weight, const double norm_eps, const double hc_eps,
    const int64_t sinkhorn_iters, const float layer_norm_eps, Tensor out,
    Tensor post, Tensor comb) const {
  Run(input, fn, scale, base, norm_eps, hc_eps, sinkhorn_iters,
      layer_norm_weight, layer_norm_eps, out, post, comb);
}

void Operator<MhcPre, Device::Type::kMoore, 16>::Run(
    const Tensor input, const Tensor fn, const Tensor scale, const Tensor base,
    const double norm_eps, const double hc_eps, const int64_t sinkhorn_iters,
    const std::optional<Tensor> layer_norm_weight, const float layer_norm_eps,
    Tensor out, Tensor post, Tensor comb, uint8_t* packed,
    float* packed_scales) const {
  mhc_detail::CheckDisjoint(out, {input, fn, scale, base, post, comb});
  mhc_detail::CheckDisjoint(post, {input, fn, scale, base, comb});
  mhc_detail::CheckDisjoint(comb, {input, fn, scale, base});
  if (layer_norm_weight) {
    mhc_detail::CheckDisjoint(out, {*layer_norm_weight});
    mhc_detail::CheckDisjoint(post, {*layer_norm_weight});
    mhc_detail::CheckDisjoint(comb, {*layer_norm_weight});
  }
  auto& s = *state_;
  if (!s.tokens) return;
  std::lock_guard lock(mutex_);
  s.Prepare(norm_eps, hc_eps, sinkhorn_iters, layer_norm_weight.has_value());
  assert((!workspace_ || workspace_size_in_bytes_ >= s.bytes) &&
         "MATE mHC workspace is too small.");
  if (!workspace_ && !s.default_workspace) {
    s.default_workspace = s.buffer.Allocate(s.bytes);
    CheckMusa(musaEventCreateWithFlags(&s.completed, musaEventDisableTiming),
              "MATE mHC event creation");
  }
  void* scratch = workspace_ ? workspace_ : s.default_workspace;
  const auto stream = static_cast<musaStream_t>(stream_);
  if (!workspace_ && s.last_stream && *s.last_stream != stream)
    CheckMusa(musaStreamWaitEvent(stream, s.completed, 0),
              "MATE mHC workspace wait");
  const Tensor flat{const_cast<void*>(input.data()),
                    {s.tokens, 4 * s.hidden},
                    DataType::kBFloat16,
                    s.device};
  const Tensor mul{scratch,
                   {static_cast<size_t>(s.splits), s.tokens, 24},
                   DataType::kFloat32,
                   s.device};
  const Tensor sqr{static_cast<float*>(scratch) + s.splits * s.tokens * 24,
                   {static_cast<size_t>(s.splits), s.tokens},
                   DataType::kFloat32,
                   s.device};
  const View a(flat), b(fn), d(mul), squares(sqr);
  const mate::detail::TvmStreamGuard guard{{kDLExtDev, s.device.index()},
                                           stream_};
  s.prenorm(a.Get(), b.Get(), d.Get(), squares.Get(), s.splits);
  if (layer_norm_weight) {
    mhc_detail::LaunchPreNorm(
        static_cast<const float*>(mul.data()),
        static_cast<const float*>(sqr.data()),
        static_cast<const float*>(scale.data()),
        static_cast<const float*>(base.data()), input.data(),
        layer_norm_weight->data(), out.data(), static_cast<float*>(post.data()),
        static_cast<float*>(comb.data()), s.tokens, s.hidden, s.splits,
        static_cast<float>(norm_eps), static_cast<float>(hc_eps),
        sinkhorn_iters, layer_norm_eps, stream, packed, packed_scales);
    CheckMusa(musaGetLastError(), "MATE mHC fused norm launch");
  } else {
    const Tensor comb_flat{
        comb.data(), {s.tokens, 16}, DataType::kFloat32, s.device};
    const View scales(scale), bases(base), residual(input), posts(post),
        combs(comb_flat), output(out);
    s.fuse(d.Get(), squares.Get(), scales.Get(), bases.Get(), residual.Get(),
           posts.Get(), combs.Get(), output.Get());
  }
  if (!workspace_) {
    CheckMusa(musaEventRecord(s.completed, stream),
              "MATE mHC workspace record");
    s.last_stream = stream;
  }
}

}  // namespace infini::ops
