#include "../linked_torch/tensor_view.h"
#include "../../../common/aten/gemm_execution.h"

#include <infini/ops/contracts/gemm.h>

#include <cmath>

namespace {
using namespace infini::ops;
using Contract = contracts::Gemm;
namespace torch_view = infini::ops::hygon::linked_torch;

Support qualify_gemm(const Contract::Args &args, const Contract::Attrs &attrs) {
  if (attrs.allow_reduced_precision_reduction || !attrs.allow_split_k)
    return Support::No("GEMM implementation only qualifies the default reduction policy");
  const auto alpha = attrs.alpha.value_or(1.0F);
  if (attrs.full_fp32 || alpha == 0 || !std::isfinite(alpha))
    return Support::No("Hygon ATen Gemm requires default precision and finite nonzero alpha");
  if (args.a.dtype() != args.y.dtype() || args.b.dtype() != args.y.dtype() ||
      args.a.ndim() != args.y.ndim() || args.b.ndim() != args.y.ndim() ||
      (args.y.ndim() == 3 &&
       (args.a.size(0) != args.y.size(0) || args.b.size(0) != args.y.size(0))))
    return Support::No("Hygon ATen Gemm requires matching dtypes and batch extents");
  return Support::Yes();
}

class AtenGemmPlan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    const c10::hip::HIPStreamGuard guard(torch_view::stream(context));
    auto a = torch_view::view(args.a);
    auto b = torch_view::view(args.b);
    auto y = torch_view::view(args.y);
    // Keep the pinned Hygon ATen route's storage-precision rounding.
    aten::gemm<false, false>(a, b, y, attrs.trans_a.value_or(0),
                             attrs.trans_b.value_or(0), attrs.alpha.value_or(1.0F), 0.0F);
  }
};

struct hygon_dtk_aten_gemm final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_gemm::publish(sdk::Registry &registry) {
  registry.add<Contract>({
      std::string("hygon.aten.gemm:") + Contract::hash, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return qualify_gemm(args, attrs);
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<AtenGemmPlan>();
      }, Device::Type::kHygon});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_gemm)
