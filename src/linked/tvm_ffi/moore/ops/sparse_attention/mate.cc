#include "linked/tvm_ffi/moore/ops/sparse_attention/mate.h"

#include <tvm/ffi/extra/module.h>

#include <stdexcept>

#include "linked/tvm_ffi/moore/mate.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/moore/runtime_.h"

namespace infini::ops {
namespace {
namespace mate = linked::tvm_ffi::moore;
namespace py = mate::py;

// Borrow caller storage, following the MATE mHC provider.
class View {
 public:
  explicit View(const Tensor tensor)
      : shape_(tensor.shape().begin(), tensor.shape().end()),
        strides_(tensor.strides().begin(), tensor.strides().end()),
        view_{const_cast<void*>(tensor.data()),
              {kDLExtDev, tensor.device().index()},
              static_cast<int32_t>(shape_.size()),
              {static_cast<uint8_t>(
                   tensor.dtype() == DataType::kBFloat16 ? kDLBfloat
                   : tensor.dtype() == DataType::kInt32  ? kDLInt
                                                         : kDLFloat),
               static_cast<uint8_t>(tensor.dtype() == DataType::kBFloat16 ? 16
                                                                          : 32),
               1},
              shape_.data(),
              strides_.data(),
              0} {}
  tvm::ffi::TensorView Get() const { return tvm::ffi::TensorView(&view_); }

 private:
  std::vector<int64_t> shape_, strides_;
  DLTensor view_;
};

void CheckMusa(musaError_t status, const char* operation) {
  if (status != musaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             musaGetErrorString(status));
}
}  // namespace

struct Operator<SparseAttention, Device::Type::kMoore, 16>::MateState {
  MateState(const Tensor q, const Tensor kv, const Tensor indices)
      : tokens(q.size(0)),
        heads(q.size(1)),
        device(q.device()),
        promote(q.numel() * 2 > INT32_MAX || kv.numel() * 2 > INT32_MAX ||
                indices.numel() * 4 > INT32_MAX) {
    // MATE 0.2.7 writes the unused LSE with a 64-head tile. Reserve the
    // final row's padded lanes while retaining its logical [tokens, heads].
    bytes = tokens ? (tokens * heads * 2 + 64 - heads) * sizeof(float) : 0;
    if (bytes) {
      default_workspace = buffer.Allocate(bytes);
      CheckMusa(musaEventCreateWithFlags(&completed, musaEventDisableTiming),
                "MATE sparse event creation");
    }
  }
  ~MateState() {
    if (completed) musaEventDestroy(completed);
  }

  void Prepare(double scale) {
    if (kernel.defined()) return;
    const mate::detail::PythonGilGuard gil;
    const auto package = py::module_::import("mate");
    const auto version =
        py::str(package.attr("__version__")).cast<std::string>();
    if (version.substr(0, version.find('+')) != "0.2.7")
      throw std::runtime_error("MATE sparse provider requires MATE 0.2.7");
    // Generic MODEL1 kernel behind mate.flashmla.flash_mla_sparse_fwd.
    // Call its compiled entry directly to preserve caller storage and stream.
    const auto module = py::module_::import(
        "mate.sparse_mla.tilelang.sparse_mla_model1_fwd_pipelined");
    const auto torch = py::module_::import("torch");
    const auto mps = py::module_::import("mate.mate_runtime")
                         .attr("resolve_num_mps")(
                             torch.attr("device")("musa", device.index()));
    py::object factory = module.attr("sparse_attention_fwd_kernel_model1");
    if (promote)
      factory =
          py::module_::import("mate.sparse_mla.tilelang.sparse_mla_index_type")
              .attr("_index_promotion_variant")(factory);
    const auto compiled = factory(heads, 512,
                                  py::arg("has_attn_sink") = true,
                                  py::arg("has_topk_length") = true,
                                  py::arg("is_persistence") = true);
    blocks = mps.cast<int>();
    const auto executable = mate::detail::TileLangModule(compiled);
    kernel_module = mate::detail::RetainModule(executable);
    kernel = (*kernel_module)->GetFunction("main", true).value();
  }

  int blocks;
  size_t tokens, heads, bytes;
  Device device;
  bool promote;
  std::optional<tvm::ffi::Module> kernel_module;
  tvm::ffi::Function kernel;
  void* default_workspace{nullptr};
  CudaDeviceBuffer<Runtime<Device::Type::kMoore>> buffer;
  musaEvent_t completed{nullptr};
  bool recorded{false};
};

bool Operator<SparseAttention, Device::Type::kMoore, 16>::supports(
    const Tensor q, const Tensor kv, const Tensor indices,
    const Tensor topk_length, const Tensor sink, const double,
    const Tensor out) {
  if (q.dtype() != DataType::kBFloat16 || indices.dtype() != DataType::kInt32 ||
      topk_length.dtype() != DataType::kInt32 ||
      sink.dtype() != DataType::kFloat32 || q.ndim() != 3 || kv.ndim() != 3 ||
      indices.ndim() != 3 || q.size(2) != 512 || !kv.size(0) || !q.size(1) ||
      q.size(1) > 64 || !indices.size(2) || indices.size(2) % 64)
    return false;
  for (const auto tensor : {q, kv, indices, topk_length, sink, out})
    if (!tensor.IsContiguous()) return false;
  return true;
}

Operator<SparseAttention, Device::Type::kMoore, 16>::Operator(
    const Tensor q, const Tensor kv, const Tensor indices,
    const Tensor topk_length, const Tensor sink, const double scale, Tensor out)
    : SparseAttention(q, kv, indices, topk_length, sink, scale, out) {
  assert(supports(q, kv, indices, topk_length, sink, scale, out));
  state_ = std::make_unique<MateState>(q, kv, indices);
}

Operator<SparseAttention, Device::Type::kMoore, 16>::~Operator() = default;

size_t Operator<SparseAttention, Device::Type::kMoore,
                16>::workspace_size_in_bytes() const {
  return state_->bytes;
}

void Operator<SparseAttention, Device::Type::kMoore, 16>::operator()(
    const Tensor q, const Tensor kv, const Tensor indices,
    const Tensor topk_length, const Tensor sink, const double scale,
    Tensor out) const {
  auto& s = *state_;
  if (!s.tokens) return;
  const auto begin = reinterpret_cast<uintptr_t>(out.data());
  const auto end = begin + out.numel() * 2;
  for (const auto tensor : {q, kv, indices, topk_length, sink}) {
    const auto other = reinterpret_cast<uintptr_t>(tensor.data());
    if (begin < other + tensor.numel() * kDataTypeToSize.at(tensor.dtype()) &&
        other < end)
      throw std::invalid_argument(
          "SparseAttention output must not alias inputs");
  }
  std::lock_guard lock(mutex_);
  s.Prepare(scale);
  if (workspace_ && workspace_size_in_bytes_ < s.bytes)
    throw std::invalid_argument("MATE sparse workspace is too small");
  const auto stream = static_cast<musaStream_t>(stream_);
  if (!workspace_ && s.recorded)
    CheckMusa(musaStreamWaitEvent(stream, s.completed, 0),
              "MATE sparse workspace wait");
  void* scratch = workspace_ ? workspace_ : s.default_workspace;
  const Tensor max_logits{
      scratch, {s.tokens, s.heads}, DataType::kFloat32, s.device};
  const Tensor lse{static_cast<float*>(scratch) + s.tokens * s.heads,
                   {s.tokens, s.heads},
                   DataType::kFloat32,
                   s.device};
  const View query(q), cache(kv), selected(indices), output(out),
      max_view(max_logits), lse_view(lse), lengths(topk_length), sinks(sink);
  const mate::detail::TvmStreamGuard guard{{kDLExtDev, s.device.index()},
                                           stream_};
  s.kernel(query.Get(), cache.Get(), selected.Get(), output.Get(),
           max_view.Get(), lse_view.Get(), lengths.Get(), sinks.Get(),
           scale * 1.44269504, s.blocks, int64_t(kv.numel() * 2));
  if (!workspace_) {
    CheckMusa(musaEventRecord(s.completed, stream),
              "MATE sparse workspace record");
    s.recorded = true;
  }
}
}  // namespace infini::ops
