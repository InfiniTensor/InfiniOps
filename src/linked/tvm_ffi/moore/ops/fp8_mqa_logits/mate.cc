#include "linked/tvm_ffi/moore/ops/fp8_mqa_logits/mate.h"

#include <tvm/ffi/extra/module.h>

#include <map>

#include "linked/tvm_ffi/moore/mate.h"
#include "native/cuda/moore/runtime_.h"

namespace infini::ops {
namespace {
namespace mate = linked::tvm_ffi::moore;
namespace py = mate::py;

// Out-only host adapter for MATE 0.2.7 mqa_logits_kern.j2. The device
// mathematics remains in MATE's Mp31Fp8NonPagedMqaLogits header.
// MATE Apache-2.0 terms: LICENSE.
const char* kSource = R"mate(
#include <cmath>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>
#include <musa_runtime.h>
#include "mate/gemm/deep_gemm/mp31_fp8_mqa_logits.hpp"
#include "mutlass/device_kernel.h"
#include "op_utils.hpp"
using namespace mute;

__global__ void store_logical_logits(const float* scratch,
                                     const int32_t* starts,
                                     const int32_t* ends, int64_t columns,
                                     int64_t scratch_stride, int64_t width,
                                     int64_t out_stride, bool clean_logits,
                                     bool compressed, float* out) {
  const int64_t row = blockIdx.x;
  const int64_t lo = max(int64_t{0}, min(int64_t{starts[row]}, columns));
  const int64_t hi = max(lo, min(int64_t{ends[row]}, columns));
  const int64_t offset = compressed ? lo : 0;
  const int64_t first = clean_logits || compressed ? 0 : lo;
  const int64_t stop = clean_logits ? width : min(width, hi - offset);
  for (int64_t j = first + threadIdx.x; j < stop; j += blockDim.x) {
    const int64_t col = j + offset;
    out[row * out_stride + j] =
        col >= lo && col < hi ? scratch[row * scratch_stride + col] : -INFINITY;
  }
}

void fp8_mqa_logits_out(ffi::TensorView q, ffi::TensorView kv,
                       ffi::TensorView weights, ffi::TensorView starts,
                       ffi::TensorView ends, ffi::TensorView scales,
                       ffi::TensorView scratch, ffi::TensorView out,
                       bool clean_logits, bool compressed, int64_t num_mps) {
  ffi::MUSADeviceGuard guard(q.device().device_id);
  const int64_t rows = q.size(0), columns = kv.size(0), heads = q.size(1);
  auto sq = make_stride(q.stride(1), _1{});
  auto sk = make_stride(kv.stride(0), _1{});
  auto ss = make_stride(scales.stride(0), _0{});
  auto sw = make_stride(_1{}, rows * heads);
  auto so = make_stride(scratch.stride(0), _1{});
  using Element = mutlass::float_e4m3_t;
  using Kernel = mate::deep_gemm::Mp31Fp8NonPagedMqaLogits<
      false, 2, INFINIOPS_MQA_HEADS, 128, 128,
      decltype(sq), decltype(sk), decltype(ss), decltype(sw), decltype(so)>;
  typename Kernel::Arguments args{
      .q_group = static_cast<int32_t>((rows + 1) / 2),
      .seq_kv = static_cast<int32_t>(columns),
      .num_heads = static_cast<int32_t>(heads),
      .head_dim = 128,
      .total_seq_q = static_cast<int32_t>(rows),
      .ptr_q = static_cast<Element const*>(q.data_ptr()),
      .stride_q = sq,
      .ptr_k = static_cast<Element const*>(kv.data_ptr()),
      .stride_k = sk,
      .ptr_sfk = static_cast<float*>(scales.data_ptr()),
      .stride_sfk = ss,
      .ptr_weights = static_cast<float*>(weights.data_ptr()),
      .stride_weights = sw,
      .ptr_ks = static_cast<int32_t*>(starts.data_ptr()),
      .ptr_ke = static_cast<int32_t*>(ends.data_ptr()),
      .ptr_logits = static_cast<float*>(scratch.data_ptr()),
      .stride_logits = so,
      .max_seq_kv = static_cast<int32_t>(columns),
  };
  auto params = Kernel::to_underlying_arguments(args);
  const auto stream = get_stream(q.device());
  mutlass::device_kernel<Kernel>
      <<<num_mps, Kernel::MaxThreadsPerBlock,
         Kernel::SharedStorageSize, stream>>>(params);
  MATE_MUSA_RUNTIME_CHECK(musaGetLastError());
  if (scratch.data_ptr() == out.data_ptr()) return;
  store_logical_logits<<<rows, 256, 0, stream>>>(
      static_cast<const float*>(scratch.data_ptr()),
      static_cast<const int32_t*>(starts.data_ptr()),
      static_cast<const int32_t*>(ends.data_ptr()), columns, scratch.stride(0),
      out.size(1), out.stride(0), clean_logits, compressed,
      static_cast<float*>(out.data_ptr()));
  MATE_MUSA_RUNTIME_CHECK(musaGetLastError());
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fp8_mqa_logits_out, fp8_mqa_logits_out);
)mate";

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
                 tensor.dtype() == DataType::kUInt8   ? kDLFloat8_e4m3fn
                 : tensor.dtype() == DataType::kInt32 ? kDLInt
                                                      : kDLFloat),
             static_cast<uint8_t>(tensor.dtype() == DataType::kUInt8 ? 8 : 32),
             1},
            shape_.data(),
            strides_.data(),
            0} {}
  tvm::ffi::TensorView Get() const { return tvm::ffi::TensorView(&view_); }

 private:
  std::vector<int64_t> shape_, strides_;
  DLTensor view_;
};
}  // namespace

struct Operator<Fp8MqaLogits, Device::Type::kMoore, 16>::MateState {
  MateState(const Tensor q, const Tensor kv, bool clean_logits, bool compressed)
      : heads(q.size(1)),
        rows((q.size(0) + 1) / 2 * 2),
        stride((kv.size(0) + 135) / 8 * 8),
        bytes(0) {
    // The kernel writes complete 2-by-128 tiles, including the final tile.
    if (kv.size(0) &&
        (clean_logits || compressed || q.size(0) != rows || kv.size(0) % 128)) {
      bytes = rows * stride * sizeof(float);
    }
    musaDeviceProp props{};
    if (musaGetDeviceProperties(&props, q.device().index()) != musaSuccess)
      throw std::runtime_error("MATE MQA device property query failed");
    num_mps = props.multiProcessorCount;
  }

  void Prepare(int device) {
    if (kernel.defined()) return;
    using Loaded =
        std::pair<std::optional<tvm::ffi::Module>, tvm::ffi::Function>;
    static thread_local std::map<std::pair<int, size_t>, Loaded> loaded;
    const auto key = std::make_pair(device, heads);
    const auto found = loaded.find(key);
    if (found != loaded.end()) {
      module = found->second.first;
      kernel = found->second.second;
      return;
    }
    const mate::detail::PythonGilGuard gil;
    const auto package = py::module_::import("mate");
    const auto version =
        py::str(package.attr("__version__")).cast<std::string>();
    if (version.substr(0, version.find('+')) != "0.2.7")
      throw std::runtime_error("FP8 MQA provider requires MATE 0.2.7");
    const auto factory =
        py::module_::import("mate.jit.gemm.deep_gemm.mqa_logits");
    const auto config =
        factory.attr("MqaLogitsJitConfig")(2, 128, heads, 128, false);
    const auto reference = factory.attr("gen_mqa_logits_spec")(config);
    const auto name = "infiniops_fp8_mqa_logits_out_h" + std::to_string(heads);
    const auto path = py::module_::import("mate.jit.env")
                          .attr("MATE_GEN_SRC_DIR")
                          .attr("__truediv__")(name + ".mu");
    py::dict sources;
    sources[path] =
        "#define INFINIOPS_MQA_HEADS " + std::to_string(heads) + "\n" + kSource;
    const auto spec =
        py::module_::import("mate.jit.core")
            .attr("gen_jit_spec")(name, py::make_tuple(path),
                                  py::arg("extra_cuda_cflags") =
                                      reference.attr("extra_cuda_cflags"),
                                  py::arg("extra_include_paths") =
                                      reference.attr("extra_include_dirs"),
                                  py::arg("generated_sources") = sources);
    const auto executable = spec.attr("build_and_load")();
    module = mate::detail::RetainModule(executable);
    kernel = (*module)->GetFunction("fp8_mqa_logits_out", true).value();
    loaded.emplace(key, Loaded{module, kernel});
  }
  size_t heads, rows, stride, bytes;
  int64_t num_mps;
  std::optional<tvm::ffi::Module> module;
  tvm::ffi::Function kernel;
};

Operator<Fp8MqaLogits, Device::Type::kMoore, 16>::Operator(
    const Tensor q, const Tensor kv, const Tensor kv_scale,
    const Tensor weights, const Tensor start, const Tensor end,
    const bool clean_logits, const int64_t max_seqlen_k, Tensor out)
    : Fp8MqaLogits(q, kv, kv_scale, weights, start, end, clean_logits,
                   max_seqlen_k, out) {
  assert(supports(q, kv, kv_scale, weights, start, end, clean_logits,
                  max_seqlen_k, out));
  state_ = std::make_unique<MateState>(q, kv, clean_logits, max_seqlen_k > 0);
}
Operator<Fp8MqaLogits, Device::Type::kMoore, 16>::~Operator() = default;

size_t Operator<Fp8MqaLogits, Device::Type::kMoore,
                16>::workspace_size_in_bytes() const {
  return state_->bytes;
}

void Operator<Fp8MqaLogits, Device::Type::kMoore, 16>::operator()(
    const Tensor q, const Tensor kv, const Tensor kv_scale,
    const Tensor weights, const Tensor start, const Tensor end,
    const bool clean_logits, const int64_t max_seqlen_k, Tensor out) const {
  if (!q.size(0) || !kv.size(0)) return;
  std::lock_guard lock(mutex_);
  auto& s = *state_;
  s.Prepare(q.device().index());
  if (workspace_ && workspace_size_in_bytes_ < s.bytes)
    throw std::invalid_argument("MATE MQA workspace is too small.");
  const auto stream = static_cast<musaStream_t>(stream_);
  const auto release = [stream](void* ptr) { musaFreeAsync(ptr, stream); };
  std::unique_ptr<void, decltype(release)> scratch_owner(nullptr, release);
  void* ptr = workspace_;
  if (s.bytes && !ptr) {
    const auto status = musaMallocAsync(&ptr, s.bytes, stream);
    if (status != musaSuccess)
      throw std::runtime_error(musaGetErrorString(status));
    scratch_owner.reset(ptr);
  }
  const View scratch(s.bytes ? Tensor{ptr, {s.rows, s.stride}, DataType::kFloat32,
                                      q.device()}
                             : out);
  const View query(q), keys(kv), scales(kv_scale), folded(weights),
      begin(start), finish(end), output(out);
  const mate::detail::TvmStreamGuard guard({kDLExtDev, q.device().index()},
                                           stream_);
  s.kernel(query.Get(), keys.Get(), folded.Get(), begin.Get(), finish.Get(),
           scales.Get(), scratch.Get(), output.Get(), clean_logits,
           max_seqlen_k > 0, s.num_mps);
  if (scratch_owner) {
    const auto status = musaFreeAsync(scratch_owner.release(), stream);
    if (status != musaSuccess)
      throw std::runtime_error(musaGetErrorString(status));
  }
}
}  // namespace infini::ops
