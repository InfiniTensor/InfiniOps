#include "../../../common/copy/strided_unary.h"
#include <infini/ops/contracts/silu_and_mul.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::SiluAndMul;
constexpr auto device = Device::Type::kAscend;

class SiluAndMulPlan final : public sdk::Implementation<Contract> {
public:
  explicit SiluAndMulPlan(const Contract::Args &args) : submission_(args.input, args.out, true) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<aclrtStream>(context.stream), args.input, args.out, args.out.shape(), &context);
  }

private:
  ascend::aclnn::SiluAndMulSubmission submission_;
};

struct ascend_aclnn_silu_and_mul final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_silu_and_mul::publish(sdk::Registry &registry) {
  movement::register_strided<Contract, SiluAndMulPlan>(registry, device, "ascend.aclnn.views.");
  const std::string id = std::string("pilot.ascend.silu_and_mul.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (context.device.type() != device)
          return Support::No("wrong provider device");
        const auto dtype = args.input.dtype();
        bool supported_rank = args.input.ndim() == 2;
#ifdef INFINIOPS_ASCEND_PACKED_SILU_BATCHED
        // The legacy packed projection uses a leading batch axis. Keep its
        // real descriptor in the selection key and split only the last axis.
        supported_rank |= args.input.ndim() == 3 && dtype == DataType::kBFloat16;
#endif
        if (!context.stream || (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 &&
                                dtype != DataType::kBFloat16) ||
            !supported_rank || !args.out.numel() ||
            !args.input.IsContiguous() || !args.out.IsContiguous())
          return Support::No("Ascend packed SiLU requires supported nonempty contiguous FP16, BF16, or FP32 "
                             "views on an explicit stream");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<SiluAndMulPlan>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_silu_and_mul)
