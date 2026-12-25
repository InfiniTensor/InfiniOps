#include "../linked_torch/tensor_view.h"
#include "../../../common/aten/add_execution.h"

#include <infini/ops/contracts/add.h>

namespace {
using namespace infini::ops;
using Contract = contracts::Add;
namespace torch_view = infini::ops::hygon::linked_torch;

class AtenAddPlan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    const c10::hip::HIPStreamGuard guard(torch_view::stream(context));
    const auto input = torch_view::view(args.input);
    const auto other = torch_view::view(args.other);
    auto out = torch_view::view(args.out);
    aten::add(out, input, other, at::Scalar(attrs.alpha));
  }
};

struct hygon_dtk_aten_add final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_add::publish(sdk::Registry &registry) {
  registry.add<Contract>({
      std::string("hygon.aten.add:") + Contract::hash, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return rules::scalar_detail::floating_storage(args.out.dtype())
            ? Support::Yes()
            : Support::No("Hygon ATen Add qualifies floating-point storage");
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<AtenAddPlan>();
      }, Device::Type::kHygon});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_add)
