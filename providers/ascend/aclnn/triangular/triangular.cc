#include <infini/ops/contracts/tril.h>
#include <infini/ops/contracts/triu.h>

#include "execution.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;

template <class Contract, bool Upper>
class TriangularPlan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    ascend::aclnn::submit_triangular<Upper>(static_cast<aclrtStream>(context.stream),
                                          args.input, attrs.diagonal, args.out, poisoned_);
  }

private:
  bool poisoned_ = false;
};

template <class Contract, bool Upper>
void register_mask(sdk::Registry &registry, const char *provider_id) {
  const auto id = std::string(provider_id) + ":" + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const typename Contract::Args &args,
         const typename Contract::Attrs &) {
        if (!context.stream || args.input.dtype() != DataType::kFloat32 ||
            args.input.ndim() != 2 || !args.input.numel() ||
            !args.input.IsContiguous() || !args.out.IsContiguous())
          return Support::No("Ascend triangular masking requires nonempty contiguous rank-two float32 views on an explicit stream");
        return Support::Yes();
      },
      [](const Context &, const typename Contract::Args &,
         const typename Contract::Attrs &) {
        return std::make_unique<TriangularPlan<Contract, Upper>>();
      },
      device});
#ifndef INFINIOPS_BUILDING_LIBRARY
  registry.set_default<Contract>(device, id);
#endif
}

void register_triangular(sdk::Registry &registry) {
  register_mask<contracts::Tril, false>(registry, "pilot.ascend.tril.0");
  register_mask<contracts::Triu, true>(registry, "pilot.ascend.triu.0");
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(ascend_aclnn_triangular, register_triangular)
