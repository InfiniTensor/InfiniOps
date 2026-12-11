#include <infini/ops/contracts/gelu_backward.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <maca_fp16.h>
#include <common/maca_bfloat16.h>
#include <algorithm>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::GeluBackward;
constexpr auto device = Device::Type::kMetax;

template<class T>
__global__ void gelu_backward_kernel(const T *grad, const T *input, T *output,
                                     std::size_t n, bool approximate) {
  constexpr float sqrt_2_over_pi = 0.7978845608028654f;
  constexpr float inv_sqrt_2 = 0.7071067811865475f;
  constexpr float inv_sqrt_2pi = 0.3989422804014327f;
  constexpr float k = 0.044715f;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    const float x = float(input[i]);
    float derivative;
    if (approximate) {
      const float x2 = x * x;
      const float t = tanhf(sqrt_2_over_pi * (x + k * x * x2));
      derivative = 0.5f * (1.0f + t) +
                   0.5f * x * (1.0f - t * t) * sqrt_2_over_pi * (1.0f + 3.0f * k * x2);
    } else {
      derivative = 0.5f * (1.0f + erff(x * inv_sqrt_2)) +
                   x * expf(-0.5f * x * x) * inv_sqrt_2pi;
    }
    output[i] = T(float(grad[i]) * derivative);
  }
}
template<class T>
void launch(const Context &ctx, const Contract::Args &a, unsigned grid, bool approximate) {
  gelu_backward_kernel<<<grid, 256, 0, static_cast<mcStream_t>(ctx.stream)>>>(
      static_cast<const T *>(a.grad_output.data()), static_cast<const T *>(a.input.data()),
      static_cast<T *>(const_cast<void *>(a.grad_input.data())), a.grad_input.numel(), approximate);
}
class Plan final : public sdk::Kernel<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    const auto n = a.grad_input.numel();
    if (!n) return;
    const auto grid = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    if (a.input.dtype() == DataType::kFloat32) launch<float>(ctx, a, grid, attrs.tanh_approximation);
    else if (a.input.dtype() == DataType::kFloat16) launch<__half>(ctx, a, grid, attrs.tanh_approximation);
    else launch<__maca_bfloat16>(ctx, a, grid, attrs.tanh_approximation);
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }
};
void register_provider(sdk::Registry &registry) {
  const auto id = std::string("metax.maca.gelu_backward:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
      const auto type = a.input.dtype();
      int current = -1;
      if (ctx.device.type() != device ||
          (type != DataType::kFloat32 && type != DataType::kFloat16 && type != DataType::kBFloat16) ||
          !a.input.IsContiguous() || !a.grad_output.IsContiguous() || !a.grad_input.IsContiguous() ||
          a.grad_input.numel() > std::numeric_limits<std::ptrdiff_t>::max() / a.grad_input.element_size() ||
          mcGetDevice(&current) != mcSuccess || current != ctx.device.index())
        return Support::No("MetaX GeluBackward requires contiguous floating tensors on the active device");
      if (ctx.stream) {
        mcCtx_t active{}, owner{};
        if (mcCtxGetCurrent(&active) != mcSuccess || !active ||
            mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream), &owner) != mcSuccess || owner != active)
          return Support::No("MetaX GeluBackward requires a stream on the active context");
      }
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan>(); }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_REGISTER_PROVIDER_SET(metax_maca_gelu_backward, register_provider)
