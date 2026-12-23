#include <infini/ops/contracts/copy.h>

#include "qualification.h"
#include "submission.h"

#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Copy;
constexpr auto device = Device::Type::kHygon;
using Backend = hygon::CopyRuntime;

class CopyPlan final : public sdk::Implementation<Contract> {
public:
  explicit CopyPlan(const Contract::Args &args) : submission_(args.input, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out);
  }

private:
  hygon::CopySubmission submission_;
};

void register_copy(sdk::Registry &registry) {
  const auto id = std::string("pilot.hygon.copy.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        int current = -1;
        if (Backend::GetDevice(&current) != Backend::kSuccess)
          current = -1;
        return hygon::qualify_copy(context, args, current);
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        cudaDeviceProp properties{};
        if (cudaGetDeviceProperties(&properties, context.device.index()) != cudaSuccess)
          throw std::invalid_argument("Hygon Copy requires valid device launch limits");
        hygon::require_copy_launch_limits(args.out.numel(), properties.maxThreadsPerBlock,
                                          properties.maxGridSize[0]);
        return std::make_unique<CopyPlan>(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(hygon_dtk_copy, register_copy)
