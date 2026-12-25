#include <infini/ops/contracts/arange.h>
#include "../common/checked_context.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Arange;
constexpr auto device = Device::Type::kNvidia;

template <typename T>
__global__ void arange_kernel(T *out, std::size_t count, std::uint64_t start,
                              std::uint64_t step) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x)
    out[i] = static_cast<T>(start + std::uint64_t(i) * step);
}

class ArangePlan final : public sdk::Implementation<Contract> {
public:
  bool capture_safe() const override { return true; }
  void execute(const Context &ctx, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    const auto count = args.out.numel();
    if (!count) return;
    const auto grid = static_cast<unsigned>(std::min<std::size_t>(1 + (count - 1) / 256, 65535));
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    if (args.out.dtype() == DataType::kInt64)
      arange_kernel<<<grid, 256, 0, stream>>>(
          static_cast<std::uint64_t *>(const_cast<void *>(args.out.data())), count,
          std::uint64_t(attrs.start), std::uint64_t(attrs.step));
    else
      arange_kernel<<<grid, 256, 0, stream>>>(
          static_cast<std::uint32_t *>(const_cast<void *>(args.out.data())), count,
          std::uint64_t(attrs.start), std::uint64_t(attrs.step));
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};

struct nvidia_cuda_arange final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_arange::publish(sdk::Registry &registry) {
  const auto id = std::string("nvidia.cuda.arange:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
        if (ctx.device.type() != device || args.out.device() != ctx.device || !args.out.IsContiguous())
          return Support::No("NVIDIA Arange requires a contiguous vector on the active device");
        // A default-stream query can precede creation of the CUDA context.
        const auto stream = static_cast<cudaStream_t>(ctx.stream);
        if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread) {
          int current = -1;
          if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index())
            return Support::No("NVIDIA Arange requires a contiguous vector on the active device");
          return Support::Yes();
        }
        // Validation runs again during capture. Query the stream's owner
        // without invalidating capture, even for two contexts on one device.
        CUcontext owner = nullptr;
        return nvidia::checked_context(ctx, owner);
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<ArangePlan>();
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_arange)
