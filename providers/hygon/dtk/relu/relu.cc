#include "kernel.h"

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/relu/prepared_submission.h"
#include "../common/activation.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Relu;
using Backend = Runtime<Device::Type::kHygon>;

class ReluPlan final : public sdk::Implementation<Contract> {
public:
  explicit ReluPlan(const Contract::Args &args) : submission_(args.input, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out);
  }

private:
  cuda_style::PreparedReluSubmission<Backend> submission_;
};

struct hygon_dtk_relu final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_relu::publish(sdk::Registry &registry) {
  hygon::add_activation<Contract, Backend>(registry, "pilot.hygon.relu.0", hygon::prepare_relu);
}
} // namespace

namespace infini::ops::hygon {
std::unique_ptr<sdk::Kernel<contracts::Relu>>
prepare_relu(const contracts::Relu::Args &args) {
  return std::make_unique<ReluPlan>(args);
}
} // namespace infini::ops::hygon

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_relu)
