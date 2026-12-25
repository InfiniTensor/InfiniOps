#include <infini/ops/contracts/fused_add_rms_norm.h>

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/fused_add_rms_norm/qualification.h"
#include "../../../common/cuda_style/fused_add_rms_norm/submission.h"
#include "../common/device_qualification.h"

namespace {
using namespace infini::ops;
using Contract = contracts::FusedAddRmsNorm;
constexpr auto device = Device::Type::kHygon;
using Backend = Runtime<device>;

class FusedAddRmsNormPlan final : public sdk::Implementation<Contract> {
public:
  FusedAddRmsNormPlan(const Contract::Args &args, const Contract::Attrs &attrs, int block = 0)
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

struct hygon_dtk_fused_add_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_fused_add_rms_norm::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.hygon.fused_add_rms_norm.0:") + Contract::hash;
  sdk::Provider<Contract> base{
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        const auto support =
            cuda_style::qualify_fused_add_rms_norm_layout(args.input, args.residual, args.weight);
        return support ? hygon::qualify_current_device<Backend>(context, "FusedAddRmsNorm") : support;
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<FusedAddRmsNormPlan>(args, attrs);
      },
      device};
  registry.add<Contract>(base);
#ifdef INFINIOPS_DTK_NORM_BLOCKS
  for (int block : {INFINIOPS_DTK_NORM_BLOCKS}) {
    auto variant = base;
    variant.id = "hygon.dtk.fused_add_rms_norm.b" + std::to_string(block);
    variant.prepare = [block](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
      return std::make_unique<FusedAddRmsNormPlan>(args, attrs, block);
    };
    registry.add<Contract>(std::move(variant));
  }
#endif
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_fused_add_rms_norm)
