#include "../common/active_stream.h"
#include <infini/ops/contracts/cos.h>
#include <infini/ops/contracts/sin.h>
#include <infini/ops/contracts/exp.h>
#include <infini/ops/contracts/log.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kNvidia;

using infini::ops::nvidia::owns_stream;

template <class Op>
Support supports(const Context &context, const typename Op::Args &args, const typename Op::Attrs &) {
  if (args.input.device() != context.device || args.out.device() != context.device ||
      args.input.dtype() != DataType::kFloat32 || args.out.dtype() != DataType::kFloat32 ||
      !args.input.IsContiguous() || !args.out.IsContiguous())
    return Support::No("NVIDIA unary math requires contiguous FP32 on the selected device");
  if (!owns_stream(context)) return Support::No("NVIDIA unary math requires the current context's stream");
  return Support::Yes();
}

template <class Op>
__global__ void transform(const float *input, float *out, std::uint64_t count) {
  for (std::uint64_t i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::uint64_t(blockDim.x) * gridDim.x) {
    if constexpr (std::is_same_v<Op, contracts::Cos>) out[i] = cosf(input[i]);
    else if constexpr (std::is_same_v<Op, contracts::Sin>) out[i] = sinf(input[i]);
    else if constexpr (std::is_same_v<Op, contracts::Exp>) out[i] = expf(input[i]);
    else {
      static_assert(std::is_same_v<Op, contracts::Log>);
      out[i] = logf(input[i]);
    }
  }
}

template <class Op>
class Plan final : public sdk::Implementation<Op> {
 public:
  bool capture_safe() const override { return false; }

  void execute(const Context &context, const typename Op::Args &args,
               const typename Op::Attrs &) override {
    // Registry validation checks storage, metadata and the active stream for every call.
    const std::uint64_t count = args.input.numel();
    if (!count) return;
    constexpr unsigned threads = 256;
    const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>(65535, 1 + (count - 1) / threads));
    transform<Op><<<blocks, threads, 0, static_cast<cudaStream_t>(context.stream)>>>(
        static_cast<const float *>(args.input.data()), static_cast<float *>(const_cast<void *>(args.out.data())), count);
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};

template <class Op>
void add(sdk::Registry &registry, const std::string &id) {
  registry.add<Op>({id, Op::hash, supports<Op>,
      [](const Context &, const typename Op::Args &, const typename Op::Attrs &) {
        return std::make_unique<Plan<Op>>();
      }, device});
  registry.set_default<Op>(device, id);
}

struct nvidia_cuda_trigonometric final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_trigonometric::publish(sdk::Registry &registry) {
  add<contracts::Cos>(registry, "nvidia.cuda.cos");
  add<contracts::Exp>(registry, "nvidia.cuda.exp");
  add<contracts::Log>(registry, "nvidia.cuda.log");
  add<contracts::Sin>(registry, "nvidia.cuda.sin");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_trigonometric)
