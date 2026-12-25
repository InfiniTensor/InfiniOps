#include "kernel.h"
#include <infini/ops/contracts/stable_sort.h>
#include <memory>
#include <string>
namespace {
using namespace infini::ops;
using Contract = contracts::StableSort;
constexpr auto device = Device::Type::kCambricon;

Support qualify(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
  if (ctx.device.type() != device || !ctx.stream || a.input.numel() > cambricon::max_sort_entries)
    return Support::No("BANG StableSort requires a queue and a short on-chip vector");
  int active = -1;
  if (cnrtGetDevice(&active) != cnrtSuccess || active < 0 ||
      static_cast<std::size_t>(active) != ctx.device.index())
    return Support::No("BANG StableSort requires its owning device");
  return Support::Yes();
}
class Plan final : public sdk::Implementation<Contract> {
public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attr) override {
    cambricon::stable_sort(a.input.data(), const_cast<void *>(a.values.data()),
        const_cast<void *>(a.indices.data()), int(a.input.numel()), attr.descending,
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
struct cambricon_bang_stable_sort final {
  static void publish(sdk::Registry &r);
};

void cambricon_bang_stable_sort::publish(sdk::Registry &r) {
  const auto id = std::string("cambricon.bang.stable_sort:") + Contract::hash;
  r.add<Contract>({id, Contract::hash, qualify,
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Plan>();
      }, device});
  r.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_stable_sort)
