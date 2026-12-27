#include "linked/tvm_ffi/moore/ops/paged_sparse_attention_infinilm/mate.h"

#include <tvm/ffi/extra/module.h>

#include "linked/tvm_ffi/moore/mate.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/moore/runtime_.h"

namespace infini::ops {
namespace {
namespace mate = linked::tvm_ffi::moore;
namespace py = mate::py;

class View {
 public:
  explicit View(const Tensor tensor, bool fp8 = false)
      : shape_(tensor.shape().begin(), tensor.shape().end()),
        strides_(tensor.strides().begin(), tensor.strides().end()),
        view_{const_cast<void*>(tensor.data()),
              {kDLExtDev, tensor.device().index()},
              static_cast<int32_t>(shape_.size()),
              {static_cast<uint8_t>(
                   fp8                                     ? kDLFloat8_e4m3fn
                   : tensor.dtype() == DataType::kUInt8    ? kDLUInt
                   : tensor.dtype() == DataType::kBFloat16 ? kDLBfloat
                   : tensor.dtype() == DataType::kInt32    ? kDLInt
                                                           : kDLFloat),
               static_cast<uint8_t>(kDataTypeToSize.at(tensor.dtype()) * 8), 1},
              shape_.data(),
              strides_.data(),
              0},
        tensor_(&view_) {}
  const tvm::ffi::TensorView& Get() const { return tensor_; }

 private:
  std::vector<int64_t> shape_, strides_;
  DLTensor view_;
  tvm::ffi::TensorView tensor_;
};

void CheckMusa(musaError_t status, const char* operation) {
  if (status != musaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             musaGetErrorString(status));
}

// Three zero-copy typed views of the same MODEL1 page allocation.
Tensor CacheView(const Tensor cache, int64_t page_size, bool rope) {
  const size_t divisor = rope ? 2 : 1;
  return Tensor{const_cast<void*>(cache.data()),
                {cache.size(0), static_cast<size_t>(page_size * 584) / divisor},
                rope ? DataType::kBFloat16 : DataType::kUInt8,
                cache.device(),
                {cache.stride(0) / static_cast<int64_t>(divisor), 1}};
}
}  // namespace

struct Operator<PagedSparseAttentionInfinilm, Device::Type::kMoore,
                16>::MateState {
  MateState(const Tensor q, const Tensor cache, const Tensor indices,
            const std::optional<Tensor> extra_cache,
            const std::optional<Tensor> extra_indices, const Tensor metadata)
      : batch(q.size(0)),
        seq(q.size(1)),
        heads(q.size(2)),
        parts(metadata.size(0)),
        device(q.device()) {
    lse_elements = batch * heads * seq;
    partial_rows = (batch + parts) * seq * heads;
    bytes =
        (lse_elements + (parts > 1 ? partial_rows * 513 : 0)) * sizeof(float);
    const auto large = [](const Tensor tensor) {
      size_t span = 1;
      for (size_t i = 0; i < tensor.ndim(); ++i)
        span += (tensor.size(i) - 1) * tensor.stride(i);
      return span * kDataTypeToSize.at(tensor.dtype()) > INT32_MAX;
    };
    promote = large(q) || large(cache) || large(indices) ||
              partial_rows * 512 * sizeof(float) > INT32_MAX;
    if (extra_cache)
      promote = promote || large(*extra_cache) || large(*extra_indices);
    narrow_loads = cache.stride(0) % 16 != 0 ||
                   (extra_cache && extra_cache->stride(0) % 16 != 0);
  }
  ~MateState() {
    if (completed) musaEventDestroy(completed);
  }

  void Prepare(int64_t page_size, int64_t extra_page_size, bool has_extra,
               double scale) {
    if (kernel.defined()) return;
    const mate::detail::PythonGilGuard gil;
    const auto package = py::module_::import("mate");
    const auto version =
        py::str(package.attr("__version__")).cast<std::string>();
    if (version.substr(0, version.find('+')) != "0.2.7")
      throw std::runtime_error("Paged Sparse FlashMLA requires MATE 0.2.7");
    py::object factory =
        py::module_::import(
            "mate.sparse_mla.tilelang.sparse_mla_model1_decode_fwd_scheduled")
            .attr("sparse_attention_decode_fwd_scheduled_kernel_model1");
    if (promote)
      factory =
          py::module_::import("mate.sparse_mla.tilelang.sparse_mla_index_type")
              .attr("_index_promotion_variant")(factory);
    // Keep BM64 for short 8-head batches (MATE 0.2.7 single-cache accuracy).
    const bool use_bm16 = heads == 16 || (heads == 8 && batch >= 16);
    const auto compiled = factory(
        heads, 512, py::arg("has_extra") = has_extra,
        py::arg("block_m") = use_bm16 ? 16 : 64,
        py::arg("max_nums_splits") = parts <= 32 ? 32 : 64,
        py::arg("has_attn_sink") = true, py::arg("has_topk_length") = true,
        py::arg("has_extra_topk_length") = has_extra,
        py::arg("support_split") = parts > 1,
        py::arg("use_8byte_kv_loads") = narrow_loads);
    const auto executable = mate::detail::TileLangModule(compiled);
    module = mate::detail::RetainModule(executable);
    kernel = (*module)->GetFunction("main", true).value();
  }

  size_t batch, seq, heads, parts, lse_elements, partial_rows, bytes;
  Device device;
  bool promote, narrow_loads;
  std::optional<tvm::ffi::Module> module;
  tvm::ffi::Function kernel;
  void* default_workspace{nullptr};
  CudaDeviceBuffer<Runtime<Device::Type::kMoore>> buffer;
  musaEvent_t completed{nullptr};
  bool recorded{false};
};

Operator<PagedSparseAttentionInfinilm, Device::Type::kMoore, 16>::Operator(
    const Tensor q, const Tensor cache, const Tensor indices,
    const Tensor lengths, const Tensor sink,
    const std::optional<Tensor> extra_cache,
    const std::optional<Tensor> extra_indices,
    const std::optional<Tensor> extra_lengths, const Tensor metadata,
    const Tensor splits, const int64_t page_size, const int64_t extra_page_size,
    const double scale, Tensor out)
    : PagedSparseAttentionInfinilm(q, cache, indices, lengths, sink,
                                   extra_cache, extra_indices, extra_lengths,
                                   metadata, splits, page_size, extra_page_size,
                                   scale, out),
      state_(std::make_unique<MateState>(q, cache, indices, extra_cache,
                                         extra_indices, metadata)) {}
Operator<PagedSparseAttentionInfinilm, Device::Type::kMoore, 16>::~Operator() =
    default;

size_t Operator<PagedSparseAttentionInfinilm, Device::Type::kMoore,
                16>::workspace_size_in_bytes() const {
  return state_->bytes;
}

void Operator<PagedSparseAttentionInfinilm, Device::Type::kMoore,
              16>::operator()(const Tensor q, const Tensor cache,
                              const Tensor indices, const Tensor lengths,
                              const Tensor sink,
                              const std::optional<Tensor> extra_cache,
                              const std::optional<Tensor> extra_indices,
                              const std::optional<Tensor> extra_lengths,
                              const Tensor metadata, const Tensor splits,
                              const int64_t page_size,
                              const int64_t extra_page_size, const double scale,
                              Tensor out) const {
  std::lock_guard lock(mutex_);
  auto& s = *state_;
  s.Prepare(page_size, extra_page_size, extra_cache.has_value(), scale);
  if (workspace_ && workspace_size_in_bytes_ < s.bytes)
    throw std::invalid_argument("MATE paged sparse workspace is too small");
  if (!workspace_ && !s.default_workspace) {
    s.default_workspace = s.buffer.Allocate(s.bytes);
    CheckMusa(musaEventCreateWithFlags(&s.completed, musaEventDisableTiming),
              "MATE paged sparse event creation");
  }
  const auto stream = static_cast<musaStream_t>(stream_);
  if (!workspace_ && s.recorded)
    CheckMusa(musaStreamWaitEvent(stream, s.completed, 0),
              "MATE paged sparse workspace wait");
  auto* scratch =
      static_cast<float*>(workspace_ ? workspace_ : s.default_workspace);
  const View query(q), nope(CacheView(cache, page_size, false), true),
      rope(CacheView(cache, page_size, true)),
      scales(CacheView(cache, page_size, false)), selected(indices),
      valid(lengths), sinks(sink), schedule(metadata), partitions(splits),
      output(out),
      lse(Tensor{
          scratch, {s.batch, s.heads, s.seq}, DataType::kFloat32, s.device});
  const mate::detail::TvmStreamGuard guard({kDLExtDev, s.device.index()},
                                           stream_);
  // Keep optional view storage alive until the compiled entry returns.
  std::optional<View> extra_nope, extra_rope, extra_scales, extra_selected,
      extra_valid;
  if (extra_cache) {
    extra_nope.emplace(CacheView(*extra_cache, extra_page_size, false), true);
    extra_rope.emplace(CacheView(*extra_cache, extra_page_size, true));
    extra_scales.emplace(CacheView(*extra_cache, extra_page_size, false));
    extra_selected.emplace(*extra_indices);
    extra_valid.emplace(*extra_lengths);
  }
  std::vector<tvm::ffi::AnyView> args{query.Get(),    nope.Get(),
                                      rope.Get(),     scales.Get(),
                                      selected.Get(), valid.Get()};
  if (extra_cache)
    for (const auto* view : {&*extra_nope, &*extra_rope, &*extra_scales,
                             &*extra_selected, &*extra_valid})
      args.push_back(view->Get());
  args.push_back(sinks.Get());
  args.push_back(schedule.Get());
  args.push_back(partitions.Get());
  const View glse(Tensor{scratch + s.lse_elements,
                         {s.batch + s.parts, s.seq, s.heads},
                         DataType::kFloat32,
                         s.device});
  const View partial(
      Tensor{scratch + s.lse_elements + (s.parts > 1 ? s.partial_rows : 0),
             {s.batch + s.parts, s.seq, s.heads, 512},
             DataType::kFloat32,
             s.device});
  if (s.parts > 1) {
    args.push_back(glse.Get());
    args.push_back(partial.Get());
  }
  args.push_back(output.Get());
  args.push_back(lse.Get());
  args.emplace_back(scale * 1.44269504);
  auto divargs = [&](int64_t divisor) {
    int shift = 0;
    int64_t multiplier = 0;
    if (divisor > 1) {
      const int p = 31 + 64 - __builtin_clzll(divisor - 1);
      shift = p - 32;
      multiplier = ((int64_t{1} << p) + divisor - 1) / divisor;
    }
    args.emplace_back(multiplier);
    args.emplace_back(shift);
  };
  auto spans = [&](const Tensor& tensor, int64_t size) {
    const int64_t bytes =
        tensor.size(0) ? (tensor.size(0) - 1) * tensor.stride(0) + size * 584
                       : 0;
    args.emplace_back(bytes);
    args.emplace_back(bytes);
  };
  if (!extra_cache) divargs(page_size);
  spans(cache, page_size);
  if (extra_cache) {
    spans(*extra_cache, extra_page_size);
    divargs(page_size);
    divargs(extra_page_size);
  }
  tvm::ffi::Any result;
  s.kernel.CallPacked(args.data(), args.size(), &result);
  if (!workspace_) {
    CheckMusa(musaEventRecord(s.completed, stream),
              "MATE paged sparse workspace record");
    s.recorded = true;
  }
}
}  // namespace infini::ops
