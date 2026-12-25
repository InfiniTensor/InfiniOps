#include <infini/ops/contracts/div_scalar.h>
#include <infini/ops/contracts/mul_scalar.h>

#include <cmath>
#include <memory>

namespace {
using namespace infini::ops;
using Contract = contracts::DivScalar;
using Child = contracts::MulScalar;
constexpr auto device = Device::Type::kNvidia;
const Policy child_policy{"nvidia.cuda.mul_scalar"};

double reciprocal(double divisor) {
  return static_cast<double>(static_cast<float>(1.0 / divisor));
}

class DivPlan final : public sdk::Implementation<Contract> {
public:
  explicit DivPlan(sdk::Plan<Child> child) : child_(std::move(child)) {}
  bool capture_safe() const override { return child_.capture_safe(); }
  std::size_t workspace_size_in_bytes() const override {
    return child_.workspace_size_in_bytes();
  }
  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    child_.run(context, {args.input, args.out});
  }
private:
  sdk::Plan<Child> child_;
};

struct nvidia_cuda_pytorch_div_scalar final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_pytorch_div_scalar::publish(sdk::Registry &registry) {
  constexpr auto id = "nvidia.cuda.pytorch_div_scalar";
  registry.add_composed<Contract>(
      id, device,
      [](const Context &, const Contract::Args &, const Contract::Attrs &attrs) {
        // Multiplication implements exact FP32 division only when the
        // reciprocal is exact. Leave other scalars to a different contract.
        int exponent = 0;
        if (std::abs(std::frexp(attrs.divisor, &exponent)) != 0.5 ||
            exponent < -125 || exponent > 127)
          return Support::No("DivScalar scaling requires an exact normal FP32 power of two and reciprocal");
        return Support::Yes();
      },
      [](const sdk::Registry &local, const Context &context,
         const Contract::Args &args, const Contract::Attrs &attrs) {
        return local.can_prepare<Child>(context, {args.input, args.out},
                                        {reciprocal(attrs.divisor)}, child_policy);
      },
      [](const sdk::Registry &local, const Context &context,
         const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<DivPlan>(local.prepare<Child>(
            context, {args.input, args.out}, {reciprocal(attrs.divisor)}, child_policy));
      });
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_pytorch_div_scalar)
