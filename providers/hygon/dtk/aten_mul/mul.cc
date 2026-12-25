#include "../linked_torch/tensor_view.h"
#include "../../../common/aten/pointwise_execution.h"

#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/mul_scalar.h>

#include <type_traits>

namespace {
using namespace infini::ops;
namespace torch_view = infini::ops::hygon::linked_torch;

template <class Contract>
class AtenMulPlan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    if (!args.out.numel())
      return;
    const c10::hip::HIPStreamGuard guard(torch_view::stream(context));
    auto out = torch_view::view(args.out);
    const auto input = args.input.data() == args.out.data()
                           ? out : torch_view::view(args.input);
    if constexpr (std::is_same_v<Contract, contracts::Mul>) {
      const auto other = args.other.data() == args.out.data()
                             ? out : torch_view::view(args.other);
      aten::mul_out(out, input, other);
    } else {
      aten::mul_out(out, input, at::Scalar(attrs.alpha));
    }
  }
};

template <class Contract>
void add_mul(sdk::Registry &registry) {
  registry.add<Contract>({
      std::string("hygon.aten.mul:") + Contract::hash, Contract::hash,
      [](const Context &, const typename Contract::Args &args,
         const typename Contract::Attrs &) {
        const auto type = args.out.dtype();
        return type == DataType::kFloat32 || type == DataType::kFloat64
                   ? Support::Yes()
                   : Support::No("Hygon ATen Mul qualifies FP32 and FP64");
      },
      [](const Context &, const typename Contract::Args &,
         const typename Contract::Attrs &) {
        return std::make_unique<AtenMulPlan<Contract>>();
      },
      Device::Type::kHygon});
}

struct hygon_dtk_aten_mul final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_mul::publish(sdk::Registry &registry) {
  add_mul<contracts::Mul>(registry);
  add_mul<contracts::MulScalar>(registry);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_mul)
