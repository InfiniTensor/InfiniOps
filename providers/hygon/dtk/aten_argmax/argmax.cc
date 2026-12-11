#include "../linked_torch/unary.h"
#include "../../../common/aten/reduction_execution.h"

#include <infini/ops/contracts/argmax.h>
#include <infini/ops/contracts/argmax_numeric.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::hygon::linked_torch;
using Contract = contracts::Argmax;

void register_argmax(sdk::Registry &registry) {
  const auto submit = [](at::Tensor &out, const at::Tensor &input, const auto &attrs) {
    aten::argmax_out(out, input, attrs.dim, attrs.keepdim);
  };
  add_unary<Contract>(registry, "hygon.aten.argmax",
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      switch (args.input.dtype()) {
      case DataType::kFloat16:
      case DataType::kBFloat16:
      case DataType::kFloat32:
        return Support::Yes();
      default:
        return Support::No("Hygon ATen Argmax v1 requires FP16, BF16 or FP32 input");
      }
    }, submit);
  using Numeric = contracts::ArgmaxNumeric;
  add_unary<Numeric>(registry, "hygon.aten.argmax",
    [](const Context &, const Numeric::Args &args, const Numeric::Attrs &) {
      const auto type = args.input.dtype();
      return type == DataType::kFloat64 || type == DataType::kInt32
                 ? Support::Yes()
                 : Support::No("Hygon ATen Numeric Argmax requires FP64 or I32 input");
    }, submit);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(hygon_dtk_aten_argmax, register_argmax)
