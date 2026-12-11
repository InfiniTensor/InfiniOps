#include "../linked_torch/unary.h"
#include "../../../common/aten/reduction_execution.h"

#include <infini/ops/contracts/softmax.h>
#include <infini/ops/contracts/softmax_cast.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::hygon::linked_torch;
using Contract = contracts::Softmax;

void register_softmax(sdk::Registry &registry) {
  add_unary<Contract>(registry, "hygon.aten.softmax",
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return qualify_floating(args.input.dtype());
    },
    [](at::Tensor &out, const at::Tensor &input, const Contract::Attrs &attrs) {
      aten::softmax_out(out, input, attrs.dim, std::nullopt);
    });
  using Cast = contracts::SoftmaxCast;
  add_unary<Cast>(registry, "hygon.aten.softmax",
    [](const Context &, const Cast::Args &args, const Cast::Attrs &) {
      return args.input.dtype() == DataType::kFloat32 && args.out.dtype() == DataType::kFloat64
                 ? Support::Yes()
                 : Support::No("Hygon ATen Softmax cast qualifies FP32 to FP64");
    },
    [](at::Tensor &out, const at::Tensor &input, const Cast::Attrs &attrs) {
      aten::softmax_out(out, input, attrs.dim, std::optional{out.scalar_type()});
    });
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(hygon_dtk_aten_softmax, register_softmax)
