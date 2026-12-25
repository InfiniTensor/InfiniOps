#include "kernel.h"

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/add/exact_alias.h"
#include "qualification.h"

#include <type_traits>

namespace {
using namespace infini::ops;
using Contract = contracts::Add;
constexpr auto device = Device::Type::kHygon;
using Backend = Runtime<device>;

template <bool ExactAlias = false>
class AddPlan final : public sdk::Implementation<Contract> {
public:
  explicit AddPlan(const Contract::Args &args)
      : submission_(args.input, args.other, args.out) {}

  AddPlan(const Contract::Args &args, const Tensor::Strides &input_strides,
          const Tensor::Strides &other_strides, bool input_contiguous, bool other_contiguous)
      : submission_(args.out, input_strides, other_strides, input_contiguous, other_contiguous) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input.data(),
                    args.other.data(), const_cast<void *>(args.out.data()), attrs.alpha);
  }

private:
  std::conditional_t<ExactAlias, cuda_style::ExactAliasAddSubmission<Backend>,
                     cuda_style::AddSubmission<Backend, cuda_style::LocalMetadata<CudaDeviceBuffer<Backend>>, true>> submission_;
};

struct hygon_dtk_add final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_add::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.hygon.add.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return hygon::qualify_add(context, args.input, args.other, args.out);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return hygon::prepare_add(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

namespace infini::ops::hygon {
std::unique_ptr<sdk::Kernel<contracts::Add>> prepare_add(const contracts::Add::Args &args) {
  return std::make_unique<AddPlan<true>>(args);
}

std::unique_ptr<sdk::Kernel<contracts::Add>>
prepare_add(const contracts::Add::Args &args, const Tensor::Strides &input_strides,
            const Tensor::Strides &other_strides, bool input_contiguous, bool other_contiguous) {
  return std::make_unique<AddPlan<>>(args, input_strides, other_strides,
                                    input_contiguous, other_contiguous);
}
} // namespace infini::ops::hygon

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_add)
