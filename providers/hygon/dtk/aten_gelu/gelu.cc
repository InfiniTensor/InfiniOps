#include "../linked_torch/unary.h"
#include "../../../common/aten/pointwise_execution.h"

#include <infini/ops/contracts/gelu.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::hygon::linked_torch;
using Contract = contracts::Gelu;

struct hygon_dtk_aten_gelu final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_gelu::publish(sdk::Registry &registry) {
  add_unary<Contract>(registry, "hygon.aten.gelu",
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return qualify_floating(args.input.dtype());
    },
    [](at::Tensor &out, const at::Tensor &input, const Contract::Attrs &attrs) {
      aten::gelu(out, input, attrs.tanh_approximation ? "tanh" : "none");
    });
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_gelu)
