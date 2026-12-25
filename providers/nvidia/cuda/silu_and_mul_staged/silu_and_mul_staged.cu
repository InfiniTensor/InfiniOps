#include <infini/ops/contracts/silu_and_mul_staged.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::SiluAndMulStaged;
constexpr auto device = Device::Type::kNvidia;

template<class T> __device__ T rounded(float value);
template<> __device__ float rounded<float>(float value) { return value; }
template<> __device__ __half rounded<__half>(float value) { return __float2half_rn(value); }
template<> __device__ __nv_bfloat16 rounded<__nv_bfloat16>(float value) { return __float2bfloat16_rn(value); }

template<class T>
__global__ void staged(const T* input, T* output, std::uint64_t count, std::uint64_t width) {
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
       i < count; i += static_cast<std::uint64_t>(blockDim.x)*gridDim.x) {
    const auto row = i / width, col = i % width;
    const float gate = static_cast<float>(input[row * 2 * width + col]);
    const float value = static_cast<float>(input[row * 2 * width + width + col]);
    const T activation = rounded<T>(gate / (1.0f + expf(-gate)));
    output[i] = rounded<T>(static_cast<float>(activation) * value);
  }
}

template<class T> void launch(const Contract::Args &args, cudaStream_t stream) {
  constexpr unsigned threads = 256;
  const auto count = static_cast<std::uint64_t>(args.out.numel());
  if (!count) return;
  const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>(65535, (count + threads - 1) / threads));
  staged<T><<<blocks, threads, 0, stream>>>(static_cast<const T*>(args.input.data()),
      static_cast<T*>(const_cast<void*>(args.out.data())), count, args.out.size(1));
}

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  if (context.device.type() != device || args.input.device() != context.device ||
      args.out.device() != context.device || !context.stream)
    return Support::No("NVIDIA staged SiLU requires an explicit stream on the tensor device");
  if (args.input.ndim() != 2 || args.out.ndim() != 2 ||
      !args.input.IsContiguous() || !args.out.IsContiguous() ||
      args.out.numel() > std::numeric_limits<std::uint32_t>::max())
    return Support::No("NVIDIA staged SiLU requires contiguous rank-two tensors within its index range");
  const auto alignment = args.out.element_size();
  if (reinterpret_cast<std::uintptr_t>(args.input.data()) % alignment ||
      reinterpret_cast<std::uintptr_t>(args.out.data()) % alignment)
    return Support::No("NVIDIA staged SiLU requires element-aligned storage");
  CUcontext current = nullptr, stream_context = nullptr;
  CUdevice ordinal = -1;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current ||
      cuCtxGetDevice(&ordinal) != CUDA_SUCCESS || ordinal < 0 ||
      static_cast<std::size_t>(ordinal) != context.device.index() ||
      cuStreamGetCtx(static_cast<CUstream>(context.stream), &stream_context) != CUDA_SUCCESS ||
      stream_context != current)
    return Support::No("NVIDIA staged SiLU requires the current device and an owning stream");
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
 public:
  // Qualified with both fixed-address bindings and changed data on A100.
  bool capture_safe() const override { return true; }
  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    const auto stream = static_cast<cudaStream_t>(context.stream);
    switch (args.out.dtype()) {
    case DataType::kFloat16: launch<__half>(args, stream); break;
    case DataType::kBFloat16: launch<__nv_bfloat16>(args, stream); break;
    case DataType::kFloat32: launch<float>(args, stream); break;
    default: throw std::invalid_argument("NVIDIA staged SiLU unsupported dtype");
    }
    const auto error = cudaPeekAtLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
  }
};
struct nvidia_cuda_silu_and_mul_staged final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_silu_and_mul_staged::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cuda.silu_and_mul_staged.v2";
  registry.add<Contract>({id, Contract::hash, supports,
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan>(); }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_silu_and_mul_staged)
