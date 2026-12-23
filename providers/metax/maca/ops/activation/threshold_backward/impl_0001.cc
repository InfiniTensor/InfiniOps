#include <infini/ops/contracts/threshold_backward.h>
#include <mcr/mc_runtime.h>
#include <maca_fp16.h>
#include <common/maca_bfloat16.h>
#include <algorithm>
#include <cmath>

namespace {
using namespace infini::ops;
using Contract = contracts::ThresholdBackward;
constexpr auto device = Device::Type::kMetax;
template<class T>
__global__ void kernel(const T *gradient, const T *input, T *out, std::size_t n, float threshold) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += std::size_t(gridDim.x) * blockDim.x)
    out[i] = float(input[i]) <= threshold ? T(0.0f) : gradient[i];
}
class Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attr) override {
    auto n = a.out.numel(); if (!n) return;
    auto grid = unsigned(std::min<std::size_t>((n + 255) / 256, 65535));
    auto stream = static_cast<mcStream_t>(ctx.stream);
    auto threshold = float(attr.threshold);
#define LAUNCH(T) kernel<T><<<grid, 256, 0, stream>>>(static_cast<const T *>(a.input.data()), static_cast<const T *>(a.other.data()), static_cast<T *>(const_cast<void *>(a.out.data())), n, threshold)
    if (a.input.dtype() == DataType::kFloat32) { LAUNCH(float); }
    else if (a.input.dtype() == DataType::kFloat16) { LAUNCH(__half); }
    else { LAUNCH(__maca_bfloat16); }
#undef LAUNCH
    auto status = mcPeekAtLastError(); if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }
};
void register_provider(sdk::Registry &registry) {
  auto id = std::string("metax.maca.threshold_backward:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
      int current = -1;
      if (!a.input.IsContiguous() || !a.other.IsContiguous() || !a.out.IsContiguous() ||
          (a.input.dtype() != DataType::kFloat32 && a.input.dtype() != DataType::kFloat16 && a.input.dtype() != DataType::kBFloat16) ||
          !std::isfinite(float(attrs.threshold)) || mcGetDevice(&current) != mcSuccess || current != ctx.device.index())
        return Support::No("MetaX threshold backward requires contiguous floating tensors, finite threshold and active device");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan>(); }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_REGISTER_PROVIDER_SET(metax_maca_threshold_backward, register_provider)
