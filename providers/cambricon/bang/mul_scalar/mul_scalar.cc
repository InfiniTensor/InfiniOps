#include <infini/ops/contracts/mul_scalar.h>

#include "launch.h"

#include <cmath>
#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::MulScalar;
constexpr auto device = Device::Type::kCambricon;

Support qualify(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  int active = -1;
  if (context.device.type() != device || !context.stream ||
      cnrtGetDevice(&active) != cnrtSuccess || active != context.device.index())
    return Support::No("Cambricon MulScalar requires its current device and queue");
  if (args.input.dtype() != DataType::kFloat32 || args.out.dtype() != DataType::kFloat32 ||
      !args.input.IsContiguous() || !args.out.IsContiguous() ||
      !std::isfinite(static_cast<float>(attrs.alpha)))
    return Support::No("Cambricon MulScalar requires contiguous FP32 and a finite FP32 factor");
  return Support::Yes();
}

class MulScalarKernel final : public sdk::Implementation<Contract> {
public:
  explicit MulScalarKernel(const Context &context) {
    int cores = 0, clusters = 0;
    if (cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, context.device.index()) != cnrtSuccess ||
        cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, context.device.index()) != cnrtSuccess ||
        cores <= 0 || clusters <= 0)
      throw std::runtime_error("Cambricon MulScalar cannot query launch geometry");
    grid_ = {static_cast<unsigned>(cores), static_cast<unsigned>(clusters), 1};
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (!args.out.numel()) return;
    launch_cambricon_mul_scalar(static_cast<cnrtQueue_t>(context.stream), grid_, args.input.data(),
                                const_cast<void *>(args.out.data()), args.out.numel(),
                                static_cast<float>(attrs.alpha));
  }

private:
  cnrtDim3_t grid_{};
};

struct cambricon_bang_mul_scalar final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_mul_scalar::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.bang.mul_scalar:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, qualify,
    [](const Context &context, const Contract::Args &, const Contract::Attrs &) {
      return std::make_unique<MulScalarKernel>(context);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_mul_scalar)
