#include "../../common/copy/contiguous_cat.h"

namespace {
using namespace infini::ops;
namespace cat = movement::contiguous_cat;
using Contract = contracts::Cat;

class Plan final : public sdk::Implementation<Contract> {
  cat::Layout layout_;
public:
  Plan(const Contract::Args &args, const Contract::Attrs &attrs) : layout_(args, attrs) {}
  // Captures only device-to-device submissions. The prepared layout stores
  // offsets, and the graph owner retains the fixed input/output bindings.
  bool capture_safe() const override { return true; }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    layout_.execute(static_cast<cat::rt::Stream>(ctx.stream), args, cat::copy_rows);
  }
};

struct runtime_contiguous_cat final {
  static void publish(sdk::Registry &registry);
};

void runtime_contiguous_cat::publish(sdk::Registry &registry) {
  const auto id = std::string("runtime.contiguous.cat:") + Contract::hash;
  // Published device-specific Cat defaults still take precedence.
  registry.add<Contract>({id, Contract::hash, cat::supports,
    [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
      return std::make_unique<Plan>(args, attrs);
    },
    std::nullopt});
}
}
INFINIOPS_IMPLEMENTATION(GROUP, runtime_contiguous_cat)
