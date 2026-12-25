#include "../common/active_stream.h"
#include <infini/ops/contracts/silu_backward.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::SiluBackward;
constexpr auto device = Device::Type::kNvidia;

template <class T>
__global__ void silu_backward_kernel(const T *grad, const T *input, T *output, std::uint64_t count) {
  for (std::uint64_t i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::uint64_t(blockDim.x) * gridDim.x) {
    const float x = float(input[i]);
    const float g = float(grad[i]);
    const float sigmoid = 1.0f / (1.0f + expf(-x));
    output[i] = T(g * sigmoid * (1.0f + x * (1.0f - sigmoid)));
  }
}

template <class T>
void launch(const Contract::Args &args, cudaStream_t stream) {
  constexpr unsigned threads = 256;
  const auto count = std::uint64_t(args.grad_input.numel());
  if (!count) return;
  const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>(65535, 1 + (count - 1) / threads));
  silu_backward_kernel<T><<<blocks, threads, 0, stream>>>(
      static_cast<const T *>(args.grad_output.data()), static_cast<const T *>(args.input.data()),
      static_cast<T *>(const_cast<void *>(args.grad_input.data())), count);
}
using infini::ops::nvidia::owns_stream;

bool bounded(const Tensor &tensor) {
  for (std::size_t i = 0; i < tensor.ndim(); ++i) if (!tensor.size(i)) return tensor.numel() == 0;
  std::uint64_t count = 1;
  const auto max = std::uint64_t(std::numeric_limits<std::ptrdiff_t>::max()) / tensor.element_size();
  for (std::size_t i = 0; i < tensor.ndim(); ++i) {
    const auto extent = std::uint64_t(tensor.size(i));
    if (extent > max / count) return false;
    count *= extent;
  }
  return count == tensor.numel();
}

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  const auto no = [] { return Support::No("NVIDIA SiLU backward requires aligned contiguous FP32/FP16/BF16 on the current device and an owning stream"); };
  if (!owns_stream(context) || args.input.device() != context.device || args.grad_output.device() != context.device ||
      args.grad_input.device() != context.device || !args.input.IsContiguous() ||
      !args.grad_output.IsContiguous() || !args.grad_input.IsContiguous() ||
      args.input.dtype() != args.grad_output.dtype() || args.input.dtype() != args.grad_input.dtype() ||
      (args.input.dtype() != DataType::kFloat32 && args.input.dtype() != DataType::kFloat16 &&
       args.input.dtype() != DataType::kBFloat16) || args.input.shape() != args.grad_output.shape() ||
      args.input.shape() != args.grad_input.shape() || !bounded(args.input)) return no();
  const auto align = args.input.element_size();
  for (const auto *tensor : {&args.input, &args.grad_output, &args.grad_input})
    if (reinterpret_cast<std::uintptr_t>(tensor->data()) % align) return no();
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
 public:
  explicit Plan(const Context &context) : index_(context.device.index()), stream_(context.stream) {}
  bool capture_safe() const override { return false; }
  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    if (!owns_stream(context) || context.device.index() != index_ || context.stream != stream_)
      throw std::runtime_error("NVIDIA SiLU backward plan requires its owning device and stream");
    if (!args.grad_input.numel()) return;
    const auto stream = static_cast<cudaStream_t>(context.stream);
    switch (args.input.dtype()) {
      case DataType::kFloat32: launch<float>(args, stream); break;
      case DataType::kFloat16: launch<__half>(args, stream); break;
      case DataType::kBFloat16: launch<__nv_bfloat16>(args, stream); break;
      default: throw std::invalid_argument("NVIDIA SiLU backward unsupported dtype");
    }
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
 private:
  int index_;
  void *stream_;
};
struct nvidia_cuda_silu_backward final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_silu_backward::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cuda.silu_backward";
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &context, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Plan>(context);
      }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_silu_backward)
