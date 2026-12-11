#include "../linked_torch/unary.h"
#include "../../../common/aten/pointwise_execution.h"

#include <infini/ops/contracts/sigmoid.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::hygon::linked_torch;
using Contract = contracts::Sigmoid;

void register_sigmoid(sdk::Registry &registry) {
  add_unary<Contract>(registry, "hygon.aten.sigmoid",
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return qualify_floating(args.input.dtype());
    },
    [](at::Tensor &out, const at::Tensor &input, const Contract::Attrs &) {
      aten::sigmoid(out, input);
    });
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(hygon_dtk_aten_sigmoid, register_sigmoid)
