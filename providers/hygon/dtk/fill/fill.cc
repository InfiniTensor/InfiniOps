#include <infini/ops/contracts/fill.h>

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/fill/submission.h"
#include "../common/device_qualification.h"

#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::Fill;
constexpr auto device = Device::Type::kHygon;
using Backend = Runtime<device>;

class FillPlan final : public sdk::Implementation<Contract> {
public:
  explicit FillPlan(const Tensor &out) : submission_(out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.out, attrs.value);
  }

private:
  cuda_style::FillSubmission<Backend, true, cuda_style::LocalMetadata<CudaDeviceBuffer<Backend>>, true> submission_;
};

struct hygon_dtk_fill final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_fill::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.hygon.fill.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        constexpr auto limit = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
        if (args.out.numel() > limit)
          return Support::No("Hygon Fill exceeds the kernel index range");
        return hygon::qualify_current_device<Backend>(context, "Fill");
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<FillPlan>(args.out);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_fill)
