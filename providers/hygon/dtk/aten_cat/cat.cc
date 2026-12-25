#include "../linked_torch/tensor_view.h"
#include "../../../common/aten/tensor_execution.h"

#include <infini/ops/contracts/cat.h>

namespace {
using namespace infini::ops;
using Contract = contracts::Cat;
namespace torch_view = infini::ops::hygon::linked_torch;

class AtenCatPlan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (!args.out.numel())
      return;
    const c10::hip::HIPStreamGuard guard(torch_view::stream(context));
    std::vector<at::Tensor> inputs;
    inputs.reserve(args.inputs.size());
    for (const auto &input : args.inputs)
      inputs.push_back(torch_view::view(input));
    auto out = torch_view::view(args.out);
    aten::cat_out(out, inputs, attrs.dim);
  }
};

struct hygon_dtk_aten_cat final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_cat::publish(sdk::Registry &registry) {
  registry.add<Contract>({
      std::string("hygon.aten.cat:") + Contract::hash, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        switch (args.out.dtype()) {
        case DataType::kFloat16:
        case DataType::kBFloat16:
        case DataType::kFloat32:
        case DataType::kBool:
          return Support::Yes();
        default:
          return Support::No("Hygon ATen Cat qualifies FP16, BF16, FP32 and bool");
        }
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<AtenCatPlan>();
      },
      Device::Type::kHygon});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_cat)
