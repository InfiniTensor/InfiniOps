#include "../linked_torch/unary.h"
#include "../../../common/aten/reduction_execution.h"

#include <infini/ops/contracts/softmax.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::hygon::linked_torch;
using Contract = contracts::Softmax;

struct hygon_dtk_aten_softmax final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_softmax::publish(sdk::Registry &registry) {
  add_unary<Contract>(registry, "hygon.aten.softmax",
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      if (args.input.dtype() == args.out.dtype())
        return qualify_floating(args.input.dtype());
      return args.input.dtype() == DataType::kFloat32 && args.out.dtype() == DataType::kFloat64
                 ? Support::Yes()
                 : Support::No("Hygon ATen Softmax only qualifies FP32 to FP64 conversion");
    },
    [](at::Tensor &out, const at::Tensor &input, const Contract::Attrs &attrs) {
      std::optional<at::ScalarType> dtype;
      if (input.scalar_type() != out.scalar_type())
        dtype = out.scalar_type();
      aten::softmax_out(out, input, attrs.dim, dtype);
    });
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_softmax)
