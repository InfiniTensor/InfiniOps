#include "kernel.h"

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/rms_norm/submission.h"
#include "../common/device_qualification.h"
#include "qualification.h"

namespace {
using namespace infini::ops;
using Contract = contracts::RmsNorm;
constexpr auto device = Device::Type::kHygon;
using Backend = Runtime<device>;

template <bool NativePolicy = false>
class RmsNormPlan final : public sdk::Implementation<Contract> {
public:
  explicit RmsNormPlan(const Contract::Args &args, int block = 0)
      : submission_(args.input, args.out, block) {}

  explicit RmsNormPlan(const hygon::RmsNormNativeLayout &layout)
      : submission_(cuda_style::RmsNormLaunch{
            layout.heads, layout.width, layout.rows, layout.in_batch, layout.in_head,
            layout.out_batch, layout.out_head, 0}) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input,
                    args.weight, attrs.eps, args.out);
  }

private:
  cuda_style::RmsNormSubmission<Backend, NativePolicy> submission_;
};

struct hygon_dtk_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_rms_norm::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.hygon.rms_norm.0:") + Contract::hash;
  sdk::Provider<Contract> base{
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        const auto support = hygon::qualify_rms_norm(context, args.input, args.weight, args.out);
        return support ? hygon::qualify_current_device<Backend>(context, "RMSNorm") : support;
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return hygon::prepare_rms_norm(args);
      },
      device};
  registry.add<Contract>(base);
#ifdef INFINIOPS_DTK_NORM_BLOCKS
  for (int block : {INFINIOPS_DTK_NORM_BLOCKS}) {
    auto variant = base;
    variant.id = "hygon.dtk.rms_norm.b" + std::to_string(block);
    variant.prepare = [block](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
      return std::make_unique<RmsNormPlan<>>(args, block);
    };
    registry.add<Contract>(std::move(variant));
  }
#endif
  registry.set_default<Contract>(device, id);
}
} // namespace

namespace infini::ops::hygon {
std::unique_ptr<sdk::Kernel<contracts::RmsNorm>>
prepare_rms_norm(const contracts::RmsNorm::Args &args) {
  return std::make_unique<RmsNormPlan<>>(args);
}

void submit_rms_norm(const RmsNormNativeLayout &layout, const Context &context,
                     const contracts::RmsNorm::Args &args, const contracts::RmsNorm::Attrs &attrs) {
  // A layout is all the frozen launch needs. A projected object never
  // allocates a second kernel just to keep the original binding available.
  RmsNormPlan<true>(layout).execute(context, args, attrs);
}
} // namespace infini::ops::hygon

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_rms_norm)
