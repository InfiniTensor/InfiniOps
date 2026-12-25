#include "kernel.h"

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/softmax/submission.h"
#include "qualification.h"

#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Softmax;
constexpr auto device = Device::Type::kHygon;
using Backend = Runtime<device>;

class SoftmaxPlan final : public sdk::Implementation<Contract> {
public:
  SoftmaxPlan(const Contract::Args &args, std::size_t axis)
      : submission_(args.input, axis, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out);
  }

private:
  cuda_style::SoftmaxSubmission<Backend> submission_;
};

struct hygon_dtk_softmax final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_softmax::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.hygon.softmax.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, hygon::qualify_softmax<Backend>,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        std::size_t axis = 0;
        if (!rules::reduction_detail::axis_index(args.input, attrs.dim, axis))
          throw std::invalid_argument("Hygon Softmax axis is out of range");
        return hygon::prepare_softmax(args, axis);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

namespace infini::ops::hygon {
std::unique_ptr<sdk::Kernel<contracts::Softmax>>
prepare_softmax(const contracts::Softmax::Args &args, std::size_t axis) {
  return std::make_unique<SoftmaxPlan>(args, axis);
}
} // namespace infini::ops::hygon

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_softmax)
