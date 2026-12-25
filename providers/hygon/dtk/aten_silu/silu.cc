#include "../linked_torch/unary.h"
#include "../../../common/aten/pointwise_execution.h"

#include <infini/ops/contracts/silu.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::hygon::linked_torch;
using Contract = contracts::Silu;

struct hygon_dtk_aten_silu final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_silu::publish(sdk::Registry &registry) {
  add_unary<Contract>(registry, "hygon.aten.silu",
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return qualify_floating(args.input.dtype());
    },
    [](at::Tensor &out, const at::Tensor &input, const Contract::Attrs &) {
      aten::silu(out, input);
    });
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_silu)
