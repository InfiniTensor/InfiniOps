#include <infini/ops/contracts/fused_add_rms_norm.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../common/cuda_style/fused_add_rms_norm/qualification.h"
#include "../../../common/cuda_style/fused_add_rms_norm/submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::FusedAddRmsNorm;
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;

class FusedAddRmsNormPlan final : public sdk::Implementation<Contract> {
public:
  FusedAddRmsNormPlan(const Contract::Args &args, const Contract::Attrs &attrs, int block)
      : dtype_(args.input.dtype()), width_(args.input.size(-1)),
        rows_(args.input.numel() / width_), input_stride_(args.input.stride(-2)),
        residual_stride_(args.residual.stride(-2)), epsilon_(attrs.epsilon), block_(block) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    cuda_style::submit_fused_add_rms_norm<Backend>(
        static_cast<Backend::Stream>(context.stream), const_cast<void *>(args.input.data()),
        const_cast<void *>(args.residual.data()), args.weight ? args.weight->data() : nullptr,
        dtype_, input_stride_, residual_stride_, rows_, width_, epsilon_, block_);
  }

private:
  DataType dtype_;
  std::size_t width_, rows_;
  std::int64_t input_stride_, residual_stride_;
  float epsilon_;
  int block_;
};

struct metax_maca_fused_add_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_fused_add_rms_norm::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.fused_add_rms_norm.0:") + Contract::hash;
  auto add = [&](const std::string &name, int block) {
    registry.add<Contract>({
        name, Contract::hash,
        [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
          int current = -1;
          if (context.device.type() != device || Backend::GetDevice(&current) != Backend::kSuccess ||
              current != context.device.index())
            return Support::No("MetaX fused residual RMS requires its owning device");
          return cuda_style::qualify_fused_add_rms_norm_layout(args.input, args.residual, args.weight);
        },
        [block](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
          return std::make_unique<FusedAddRmsNormPlan>(args, attrs, block);
        },
        device});
  };
  add(id, 0);
#ifdef INFINIOPS_TUNING_VARIANTS
  add("metax.maca.fused_add_rms_norm.b128", 128);
#endif
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_fused_add_rms_norm)
