#include <infini/ops/contracts/silu_and_mul_staged.h>
#include "../common/packed_silu.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::SiluAndMulStaged;
constexpr auto device = Device::Type::kHygon;

template<class T> __device__ float as_float(T value);
template<> __device__ float as_float<float>(float value) { return value; }
template<> __device__ float as_float<__half>(__half value) { return __half2float(value); }
template<> __device__ float as_float<__nv_bfloat16>(__nv_bfloat16 value) { return __bfloat162float(value); }
template<class T> __device__ T rounded(float value);
template<> __device__ float rounded<float>(float value) { return value; }
template<> __device__ __half rounded<__half>(float value) { return __float2half_rn(value); }
template<> __device__ __nv_bfloat16 rounded<__nv_bfloat16>(float value) { return __float2bfloat16_rn(value); }

template<class T>
__global__ void staged(const T *input, T *output, std::uint64_t count, std::uint64_t width) {
  for (std::uint64_t i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::uint64_t(blockDim.x) * gridDim.x) {
    const auto row = i / width;
    const auto col = i % width;
    const float gate = as_float(input[row * 2 * width + col]);
    const float value = as_float(input[row * 2 * width + width + col]);
    const T activation = rounded<T>(gate / (1.0f + expf(-gate)));
    output[i] = rounded<T>(as_float(activation) * value);
  }
}

template<class T>
void launch(const Contract::Args &args, cudaStream_t stream) {
  constexpr unsigned threads = 256;
  const auto count = std::uint64_t(args.out.numel());
  if (!count) return;
  const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>(65535, 1 + (count - 1) / threads));
  staged<T><<<blocks, threads, 0, stream>>>(static_cast<const T *>(args.input.data()),
      static_cast<T *>(const_cast<void *>(args.out.data())), count, std::uint64_t(args.out.size(1)));
}

bool active(const Context &context) {
  int ordinal = -1;
  return context.device.type() == device && context.stream &&
         cudaGetDevice(&ordinal) == cudaSuccess && ordinal == context.device.index();
}
Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  const auto no = [] { return Support::No("Hygon staged SiLU requires bounded, aligned, contiguous FP16/BF16/FP32 rank-two tensors on the current device and explicit stream"); };
  if (!active(context) || args.input.device() != context.device || args.out.device() != context.device ||
      args.input.ndim() != 2 || args.out.ndim() != 2 || !args.input.IsContiguous() ||
      !args.out.IsContiguous() || args.input.dtype() != args.out.dtype() ||
      (args.out.dtype() != DataType::kFloat16 && args.out.dtype() != DataType::kBFloat16 &&
       args.out.dtype() != DataType::kFloat32) ||
      args.out.numel() > std::numeric_limits<std::uint32_t>::max()) return no();
  if (args.input.size(0) != args.out.size(0) ||
      std::uint64_t(args.out.size(1)) > std::numeric_limits<std::uint64_t>::max() / 2 ||
      std::uint64_t(args.input.size(1)) != 2 * std::uint64_t(args.out.size(1))) return no();
  const auto width = std::uint64_t(args.out.size(1));
  if (width && std::uint64_t(args.out.size(0)) >
                   std::numeric_limits<std::uint32_t>::max() / width) return no();
  const auto alignment = args.out.element_size();
  if (!alignment || reinterpret_cast<std::uintptr_t>(args.input.data()) % alignment ||
      reinterpret_cast<std::uintptr_t>(args.out.data()) % alignment) return no();
  return Support::Yes();
}
class Plan final : public sdk::Implementation<Contract> {
 public:
  explicit Plan(const Context &context) : index_(context.device.index()), stream_(context.stream) {}
  // One launch on the bound stream, with geometry passed by value.
  bool capture_safe() const override { return true; }
  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    if (!active(context) || context.device.index() != index_ || context.stream != stream_)
      throw std::runtime_error("Hygon staged SiLU plan requires its owning device and stream");
    if (!args.out.numel()) return;
    const auto stream = static_cast<cudaStream_t>(context.stream);
    switch (args.out.dtype()) {
      case DataType::kFloat16: launch<__half>(args, stream); break;
      case DataType::kBFloat16:
        if (!hygon::packed_silu::launch<true>(args.input, args.out, stream))
          launch<__nv_bfloat16>(args, stream);
        break;
      case DataType::kFloat32: launch<float>(args, stream); break;
      default: throw std::invalid_argument("Hygon staged SiLU unsupported dtype");
    }
    const auto error = cudaPeekAtLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
  }
 private:
  int index_;
  void *stream_;
};
struct hygon_dtk_silu_and_mul_staged final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_silu_and_mul_staged::publish(sdk::Registry &registry) {
  const std::string id = "hygon.dtk.silu_and_mul_staged.v2";
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &context, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Plan>(context);
      }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_silu_and_mul_staged)
