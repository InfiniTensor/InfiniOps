#include "kernel.h"

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/gelu/submission.h"
#include "../common/activation.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Gelu;
using Backend = Runtime<Device::Type::kHygon>;

class GeluPlan final : public sdk::Implementation<Contract> {
public:
  explicit GeluPlan(const Contract::Args &args) : submission_(args.input, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out,
                    {attrs.tanh_approximation});
  }

private:
  cuda_style::GeluSubmission<Backend, true> submission_;
};

struct hygon_dtk_gelu final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_gelu::publish(sdk::Registry &registry) {
  hygon::add_activation<Contract, Backend>(registry, "pilot.hygon.gelu.0", hygon::prepare_gelu);
}
} // namespace

namespace infini::ops::hygon {
std::unique_ptr<sdk::Kernel<contracts::Gelu>>
prepare_gelu(const contracts::Gelu::Args &args) {
  return std::make_unique<GeluPlan>(args);
}
} // namespace infini::ops::hygon

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_gelu)
