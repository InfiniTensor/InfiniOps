#include <infini/ops/contracts/threshold_backward.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::ThresholdBackward;
bool uniform_gradient(const Tensor &t) {
  if (t.shape().size() != t.strides().size()) return false;
  for (std::size_t d = 0; d < t.shape().size(); ++d)
    if (t.shape()[d] != 1 && t.strides()[d] != 0) return false;
  return true;
}
template <bool uniform>
__global__ void threshold_backward(const float *gradient, const float *other, float *out,
                                   std::size_t count, float threshold) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x)
    out[i] = other[i] <= threshold ? 0.0f : gradient[uniform ? 0 : i];
}
class Plan final : public sdk::Implementation<Contract> {
public:
  explicit Plan(const Contract::Args &args) : uniform_(uniform_gradient(args.input)) {}
  bool capture_safe() const override { return true; }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) override {
    const auto count = args.out.numel();
    if (!count) return;
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(1 + (count - 1) / 256, 65535));
    const auto gradient = static_cast<const float *>(args.input.data());
    const auto other = static_cast<const float *>(args.other.data());
    const auto out = static_cast<float *>(const_cast<void *>(args.out.data()));
    const auto threshold = static_cast<float>(attrs.threshold);
    if (uniform_)
      threshold_backward<true><<<blocks, 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(gradient, other, out, count, threshold);
    else
      threshold_backward<false><<<blocks, 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(gradient, other, out, count, threshold);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
private:
  bool uniform_;
};
void register_provider(sdk::Registry &registry) {
  const std::string id = "hygon.dtk.threshold_backward";
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
      if (!ctx.stream || ctx.device.type() != Device::Type::kHygon)
        return Support::No("Hygon threshold backward requires an Hygon context");
      if (std::isfinite(attrs.threshold) &&
          (std::fabs(attrs.threshold) > std::numeric_limits<float>::max() ||
           (attrs.threshold != 0.0 && static_cast<float>(attrs.threshold) == 0.0f)))
        return Support::No("Hygon threshold is outside the supported FP32 scalar range");
      for (const auto *t : {&a.input, &a.other, &a.out})
        if (t->device() != ctx.device || t->dtype() != DataType::kFloat32)
          return Support::No("Hygon threshold backward requires same-device FP32 tensors");
      if ((!a.input.IsContiguous() && !uniform_gradient(a.input)) ||
          !a.other.IsContiguous() || !a.out.IsContiguous())
        return Support::No("Hygon threshold backward requires contiguous tensors or a uniform gradient");
      int current = -1;
      if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index())
        return Support::No("Hygon threshold backward requires its owning current device");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &a, const Contract::Attrs &) { return std::make_unique<Plan>(a); },
    Device::Type::kHygon});
  registry.set_default<Contract>(Device::Type::kHygon, id);
}
}
INFINIOPS_REGISTER_PROVIDER_SET(hygon_dtk_threshold_backward, register_provider)
