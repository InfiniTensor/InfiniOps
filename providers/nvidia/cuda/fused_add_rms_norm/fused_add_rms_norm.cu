#include <infini/ops/contracts/fused_add_rms_norm.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../common/cuda_style/fused_add_rms_norm/qualification.h"
#include "../../../common/cuda_style/fused_add_rms_norm/submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::FusedAddRmsNorm;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;

class FusedAddRmsNormPlan final : public sdk::Implementation<Contract> {
public:
  FusedAddRmsNormPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : dtype_(args.input.dtype()), width_(args.input.size(-1)),
        rows_(args.input.numel() / width_), input_stride_(args.input.stride(-2)),
        residual_stride_(args.residual.stride(-2)), epsilon_(attrs.epsilon) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    cuda_style::submit_fused_add_rms_norm<Backend>(
        static_cast<Backend::Stream>(context.stream), const_cast<void *>(args.input.data()),
        const_cast<void *>(args.residual.data()), args.weight ? args.weight->data() : nullptr,
        dtype_, input_stride_, residual_stride_, rows_, width_, epsilon_);
  }

private:
  DataType dtype_;
  std::size_t width_, rows_;
  std::int64_t input_stride_, residual_stride_;
  float epsilon_;
};

struct nvidia_cuda_fused_add_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_fused_add_rms_norm::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_FUSED_ADD_RMS_NORM_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.fused_add_rms_norm.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.fused_add_rms_norm";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        auto support = cuda_style::qualify_nvidia_fused_add_rms_norm(
            context, args.input, args.residual, args.weight);
        if (!support)
          return support;
        int current = -1;
        if (Backend::GetDevice(&current) != Backend::kSuccess || current != context.device.index())
          return Support::No("NVIDIA fused residual RMS requires its owning device");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<FusedAddRmsNormPlan>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_FUSED_ADD_RMS_NORM_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_fused_add_rms_norm)
