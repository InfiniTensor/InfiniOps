#include "../linked_torch/tensor_view.h"
#include "../../../common/aten/pointwise_execution.h"

#include <infini/ops/contracts/fill.h>

#include <cmath>
#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::Fill;
namespace torch_view = infini::ops::hygon::linked_torch;

Support supports(const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
  double upper = std::numeric_limits<double>::infinity();
  switch (args.out.dtype()) {
  case DataType::kFloat16: upper = 65504.0; break;
  case DataType::kBFloat16: upper = 0x1.fep127; break;
  case DataType::kFloat32: upper = std::numeric_limits<float>::max(); break;
  case DataType::kFloat64:
  case DataType::kInt32:
  case DataType::kInt64: break;
  default: return Support::No("Hygon ATen Fill supports FP16, BF16, FP32, FP64, I32 and I64");
  }
  if (std::isfinite(attrs.value) && std::abs(attrs.value) > upper)
    return Support::No("Hygon ATen Fill finite scalar exceeds the destination range");
  return Support::Yes();
}

class AtenFillPlan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (!args.out.numel())
      return;
    const auto dtype = args.out.dtype();
    const auto value = (dtype == DataType::kInt32 || dtype == DataType::kInt64)
                           ? at::Scalar(static_cast<std::int64_t>(attrs.value))
                           : at::Scalar(attrs.value);
    const c10::hip::HIPStreamGuard guard(torch_view::stream(context));
    aten::fill(torch_view::view(args.out), value);
  }
};

struct hygon_dtk_aten_fill final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_fill::publish(sdk::Registry &registry) {
  registry.add<Contract>({
      std::string("hygon.aten.fill:") + Contract::hash, Contract::hash, supports,
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<AtenFillPlan>();
      },
      Device::Type::kHygon});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_fill)
