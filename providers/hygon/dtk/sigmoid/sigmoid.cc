#include "kernel.h"

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/sigmoid/submission.h"
#include "../common/activation.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Sigmoid;
using Backend = Runtime<Device::Type::kHygon>;

class SigmoidPlan final : public sdk::Implementation<Contract> {
public:
  explicit SigmoidPlan(const Contract::Args &args) : submission_(args.input, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out);
  }

private:
  cuda_style::SigmoidSubmission<Backend> submission_;
};

struct hygon_dtk_sigmoid final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_sigmoid::publish(sdk::Registry &registry) {
  hygon::add_activation<Contract, Backend>(registry, "pilot.hygon.sigmoid.0", hygon::prepare_sigmoid);
}
} // namespace

namespace infini::ops::hygon {
std::unique_ptr<sdk::Kernel<contracts::Sigmoid>>
prepare_sigmoid(const contracts::Sigmoid::Args &args) {
  return std::make_unique<SigmoidPlan>(args);
}
} // namespace infini::ops::hygon

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_sigmoid)
