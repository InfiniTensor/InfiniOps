#include "../../common/copy/contiguous_cat.h"

namespace {
using namespace infini::ops;
namespace cat = movement::contiguous_cat;
using Contract = contracts::Cat;

class Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) override {
    cat::execute(ctx, args, attrs, cat::copy_rows);
  }
};

void register_provider(sdk::Registry &registry) {
  const auto id = std::string("runtime.contiguous.cat:") + Contract::hash;
  // Published device-specific Cat defaults still take precedence.
  registry.add<Contract>({id, Contract::hash, cat::supports,
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan>(); },
    std::nullopt});
}
}
INFINIOPS_REGISTER_PROVIDER_SET(runtime_contiguous_cat, register_provider)
