#include "../common/active_stream.h"
#include "../common/broadcast.h"
#include <infini/ops/contracts/div_tensor.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::DivTensor;
constexpr auto device = Device::Type::kNvidia;
constexpr unsigned threads = 256;
constexpr unsigned max_blocks = 65535;

using infini::ops::nvidia::Broadcast;
using infini::ops::nvidia::max_rank;
using infini::ops::nvidia::owns_stream;

template <bool linear>
__global__ void divide(const float *input, const float *other, float *out,
                       std::size_t count, Broadcast metadata) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x) {
    std::size_t a = i, b = i;
    if constexpr (!linear) offsets(metadata, i, a, b);
    out[i] = __fdiv_rn(input[a], other[b]);
  }
}

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  if (context.device.type() != device || args.out.ndim() > max_rank)
    return Support::No("NVIDIA DivTensor requires NVIDIA and broadcast rank at most four");
  for (const auto *tensor : {&args.input, &args.other, &args.out}) {
    if (tensor->device() != context.device || tensor->dtype() != DataType::kFloat32 ||
        !tensor->IsContiguous())
      return Support::No("NVIDIA DivTensor requires same-device contiguous FP32 tensors");
  }
  constexpr auto max_count = std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float);
  if (args.out.numel() > max_count)
    return Support::No("NVIDIA DivTensor output exceeds addressable indexing range");
  if (!owns_stream(context))
    return Support::No("NVIDIA DivTensor requires a stream owned by its active CUDA context");
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
public:
  explicit Plan(const Contract::Args &args)
      : metadata_(nvidia::broadcast(args.input, args.other, args.out)),
        linear_(args.input.shape() == args.out.shape() && args.other.shape() == args.out.shape()) {}

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    const auto count = args.out.numel();
    if (!count)
      return;
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(max_blocks, 1 + (count - 1) / threads));
    const auto stream = static_cast<cudaStream_t>(context.stream);
    const auto *input = static_cast<const float *>(args.input.data());
    const auto *other = static_cast<const float *>(args.other.data());
    auto *out = static_cast<float *>(const_cast<void *>(args.out.data()));
    if (linear_)
      divide<true><<<blocks, threads, 0, stream>>>(input, other, out, count, metadata_);
    else
      divide<false><<<blocks, threads, 0, stream>>>(input, other, out, count, metadata_);
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }

private:
  Broadcast metadata_;
  bool linear_;
};

struct nvidia_cuda_div_tensor final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_div_tensor::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cuda.div_tensor";
  registry.add<Contract>({id, Contract::hash, supports,
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return std::make_unique<Plan>(args);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_div_tensor)
