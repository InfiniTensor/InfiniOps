#include "../common/active_stream.h"
#include "../common/broadcast.h"
#include <infini/ops/contracts/masked_fill_scalar.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::MaskedFillScalar;
constexpr auto device = Device::Type::kNvidia;
constexpr unsigned threads = 256;
constexpr unsigned max_blocks = 65535;

using infini::ops::nvidia::Broadcast;
using infini::ops::nvidia::max_rank;
using infini::ops::nvidia::owns_stream;

template <class T, bool linear>
__global__ void fill(const T *input, const bool *mask, T *out, std::size_t count,
                     Broadcast metadata, T value) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x) {
    std::size_t source = i, predicate = i;
    if constexpr (!linear) offsets(metadata, i, source, predicate);
    out[i] = mask[predicate] ? value : input[source];
  }
}

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  if (context.device.type() != device || args.out.ndim() > max_rank)
    return Support::No("NVIDIA MaskedFillScalar requires NVIDIA and broadcast rank at most four");
  for (const auto *tensor : {&args.input, &args.mask, &args.out}) {
    if (tensor->device() != context.device || !tensor->IsContiguous())
      return Support::No("NVIDIA MaskedFillScalar requires same-device contiguous tensors");
  }
  const auto dtype = args.input.dtype();
  if ((dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) ||
      dtype != args.out.dtype() || args.mask.dtype() != DataType::kBool)
    return Support::No("NVIDIA MaskedFillScalar requires matched FP32, FP16 or BF16 and a bool mask");
  if (args.out.numel() > std::numeric_limits<std::ptrdiff_t>::max() / args.out.element_size())
    return Support::No("NVIDIA MaskedFillScalar output exceeds addressable indexing range");
  if (!owns_stream(context))
    return Support::No("NVIDIA MaskedFillScalar requires a stream owned by its active CUDA context");
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
public:
  explicit Plan(const Contract::Args &args)
      : metadata_(nvidia::broadcast(args.input, args.mask, args.out)),
        linear_(args.input.shape() == args.out.shape() && args.mask.shape() == args.out.shape()) {}

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) override {
    const auto count = args.out.numel();
    if (!count)
      return;
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(max_blocks, 1 + (count - 1) / threads));
    const auto stream = static_cast<cudaStream_t>(context.stream);
    switch (args.input.dtype()) {
      case DataType::kFloat32: launch(args, blocks, stream, static_cast<float>(attrs.value)); break;
      case DataType::kFloat16: launch(args, blocks, stream, __double2half(attrs.value)); break;
      case DataType::kBFloat16: launch(args, blocks, stream, __double2bfloat16(attrs.value)); break;
      default: throw std::invalid_argument("NVIDIA MaskedFillScalar unsupported input dtype");
    }
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }

private:
  template <class T>
  void launch(const Contract::Args &args, unsigned blocks, cudaStream_t stream, T value) {
    const auto *input = static_cast<const T *>(args.input.data());
    const auto *mask = static_cast<const bool *>(args.mask.data());
    auto *out = static_cast<T *>(const_cast<void *>(args.out.data()));
    const auto count = args.out.numel();
    if (linear_)
      fill<T, true><<<blocks, threads, 0, stream>>>(input, mask, out, count, metadata_, value);
    else
      fill<T, false><<<blocks, threads, 0, stream>>>(input, mask, out, count, metadata_, value);
  }

  Broadcast metadata_;
  bool linear_;
};

struct nvidia_cuda_masked_fill_scalar final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_masked_fill_scalar::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cuda.masked_fill_scalar";
  registry.add<Contract>({id, Contract::hash, supports,
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return std::make_unique<Plan>(args);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_masked_fill_scalar)
