#include "../linked_torch/unary.h"
#include "../../../common/aten/pointwise_execution.h"

#include <infini/ops/contracts/relu.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::hygon::linked_torch;
using Contract = contracts::Relu;

struct hygon_dtk_aten_relu final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_relu::publish(sdk::Registry &registry) {
  add_unary<Contract>(registry, "hygon.aten.relu",
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      switch (args.input.dtype()) {
      case DataType::kInt8:
      case DataType::kInt16:
      case DataType::kInt32:
      case DataType::kInt64:
      case DataType::kUInt8:
      case DataType::kFloat16:
      case DataType::kBFloat16:
      case DataType::kFloat32:
      case DataType::kFloat64:
        return rules::unary_detail::validate_storage(
            args.input, args.out, false, rules::unary_detail::Aliasing::ExactInput);
      default:
        return Support::No("Hygon ATen ReLU does not support this dtype");
      }
    },
    [](at::Tensor &out, const at::Tensor &input, const Contract::Attrs &) {
      aten::relu(out, input);
    });
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_relu)
