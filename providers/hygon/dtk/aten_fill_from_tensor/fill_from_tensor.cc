#include "../linked_torch/tensor_view.h"
#include "../../../common/aten/tensor_execution.h"

#include <infini/ops/contracts/fill_from_tensor.h>

namespace {
using namespace infini::ops;
using Contract = contracts::FillFromTensor;
namespace torch_view = infini::ops::hygon::linked_torch;

class AtenDeviceFillPlan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!args.out.numel())
      return;
    const c10::hip::HIPStreamGuard guard(torch_view::stream(context));
    const auto value = torch_view::view(args.value).view(at::IntArrayRef{});
    auto out = torch_view::view(args.out);
    aten::copy(out, value);
  }
};

struct hygon_dtk_aten_fill_from_tensor final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_fill_from_tensor::publish(sdk::Registry &registry) {
  registry.add<Contract>({
      std::string("hygon.aten.fill_from_tensor:") + Contract::hash, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        switch (args.out.dtype()) {
        case DataType::kFloat16:
        case DataType::kBFloat16:
        case DataType::kFloat32:
        case DataType::kFloat64:
        case DataType::kInt32:
        case DataType::kInt64:
          return Support::Yes();
        default:
          return Support::No("Hygon ATen device Fill supports FP16, BF16, FP32, FP64, I32 and I64");
        }
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<AtenDeviceFillPlan>();
      },
      Device::Type::kHygon});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_fill_from_tensor)
