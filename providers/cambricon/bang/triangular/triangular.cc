#include "../../../common/copy/strided_unary.h"
#include <infini/ops/contracts/tril.h>
#include <infini/ops/contracts/triu.h>

#include "submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCambricon;

template <class Contract, bool Lower>
class TriangleKernel final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    cambricon::triangular::submit(context.stream, args.input, args.out, attrs.diagonal, Lower);
  }
};

template <class Contract, bool Lower>
void register_mask(sdk::Registry &registry, const char *physical_id) {
  const std::string id = std::string(physical_id) + ":" + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const typename Contract::Args &args,
         const typename Contract::Attrs &) {
        if (context.device.type() != device)
          return Support::No("wrong provider device");
        if (!cambricon::triangular::supports(args.input, args.out))
          return Support::No("Cambricon triangular mask requires aligned, nonempty contiguous FP32 views within the native size limit");
        return Support::Yes();
      },
      [](const Context &, const typename Contract::Args &, const typename Contract::Attrs &) {
        return std::make_unique<TriangleKernel<Contract, Lower>>();
      }, device});
  movement::register_strided<Contract, TriangleKernel<Contract, Lower>>(
      registry, device, "cambricon.bang.views.");
  registry.set_default<Contract>(device, id);
}

struct cambricon_bang_triangular final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_triangular::publish(sdk::Registry &registry) {
  register_mask<contracts::Tril, true>(registry, "pilot.cambricon.tril.0");
  register_mask<contracts::Triu, false>(registry, "pilot.cambricon.triu.0");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_triangular)
