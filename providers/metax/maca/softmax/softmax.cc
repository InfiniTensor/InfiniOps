#include <infini/ops/contracts/softmax.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../common/cuda_style/softmax/submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Softmax;
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  int current = -1;
  if (context.device.type() != device || Backend::GetDevice(&current) != Backend::kSuccess ||
      current != context.device.index())
    return Support::No("MetaX Softmax requires its owning device");
  if (args.input.dtype() != args.out.dtype())
    return Support::No("Softmax requires matching storage types");
  std::size_t axis = 0;
  if (!rules::reduction_detail::axis_index(args.input, attrs.dim, axis))
    return Support::No("MetaX Softmax axis is out of range");
  const auto width = args.input.size(axis);
  constexpr auto max_rows = cuda_style::softmax_grid_extent * cuda_style::softmax_grid_extent;
  if (width && args.out.numel() / width > max_rows)
    return Support::No("MetaX Softmax exceeds the row grid limit");
  return Support::Yes();
}

class SoftmaxPlan final : public sdk::Implementation<Contract> {
public:
  SoftmaxPlan(const Contract::Args &args, std::size_t axis)
      : submission_(args.input, axis, args.out) {}

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out);
  }

private:
  cuda_style::SoftmaxSubmission<Backend> submission_;
};

void register_softmax(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.softmax.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        std::size_t axis = 0;
        if (!rules::reduction_detail::axis_index(args.input, attrs.dim, axis))
          throw std::invalid_argument("MetaX Softmax axis is out of range");
        return std::make_unique<SoftmaxPlan>(args, axis);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PACKAGE(register_softmax)
