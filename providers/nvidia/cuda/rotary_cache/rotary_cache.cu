#include <infini/ops/contracts/rotary_cache.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::RotaryCache;
constexpr auto device = Device::Type::kNvidia;

template<class T> __device__ T rounded(float x);
template<> __device__ float rounded<float>(float x) { return x; }
template<> __device__ __half rounded<__half>(float x) { return __float2half_rn(x); }
template<> __device__ __nv_bfloat16 rounded<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

template<class T>
__global__ void write_cache(T *out, std::uint64_t count, std::uint32_t width, float base) {
  const auto half = width / 2;
  for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
       i < count; i += static_cast<std::uint64_t>(blockDim.x)*gridDim.x) {
    const auto channel = i % half, position = i / half;
    const float exponent = static_cast<float>(2 * channel) / static_cast<float>(width);
    const float inv = 1.f / powf(base, exponent);
    const float phase = __fmul_rn(static_cast<float>(position), inv);
    const auto offset = position * width + channel;
    out[offset] = rounded<T>(cosf(phase));
    out[offset + half] = rounded<T>(sinf(phase));
  }
}

template<class T> void launch(const Tensor &out, float base, cudaStream_t stream) {
  constexpr unsigned threads = 256;
  const auto count = static_cast<std::uint64_t>(out.numel()) / 2;
  const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>(65535, (count + threads - 1) / threads));
  write_cache<T><<<blocks, threads, 0, stream>>>(static_cast<T *>(const_cast<void *>(out.data())), count,
                                                  static_cast<std::uint32_t>(out.size(1)), base);
}

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  if (context.device.type() != device || args.out.device() != context.device || !context.stream)
    return Support::No("NVIDIA RotaryCache requires an explicit stream on its output device");
  if (args.out.numel() > std::numeric_limits<std::uint32_t>::max() ||
      args.out.size(0) > (1u << 24) || args.out.size(1) > (1u << 24))
    return Support::No("NVIDIA RotaryCache exceeds its qualified index range");
  CUcontext current = nullptr, stream_context = nullptr;
  CUdevice current_device = -1;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current ||
      cuCtxGetDevice(&current_device) != CUDA_SUCCESS || current_device < 0 ||
      static_cast<std::size_t>(current_device) != context.device.index() ||
      cuStreamGetCtx(static_cast<CUstream>(context.stream), &stream_context) != CUDA_SUCCESS ||
      stream_context != current)
    return Support::No("NVIDIA RotaryCache requires the current device and an owning stream");
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
 public:
  bool capture_safe() const override { return true; }
  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) override {
    auto stream = static_cast<cudaStream_t>(context.stream);
    const auto base = static_cast<float>(attrs.base);
    switch (args.out.dtype()) {
    case DataType::kFloat16: launch<__half>(args.out, base, stream); break;
    case DataType::kBFloat16: launch<__nv_bfloat16>(args.out, base, stream); break;
    case DataType::kFloat32: launch<float>(args.out, base, stream); break;
    default: throw std::invalid_argument("NVIDIA RotaryCache unsupported dtype");
    }
    const auto error = cudaPeekAtLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
  }
};
struct nvidia_cuda_rotary_cache final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_rotary_cache::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cuda.rotary_cache";
  registry.add<Contract>({id, Contract::hash, supports,
    [](const Context &, const Contract::Args &, const Contract::Attrs &) {
      return std::make_unique<Plan>();
    }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_rotary_cache)
