#include <infini/ops/contracts/fused_add_rms_norm.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::FusedAddRmsNorm;
using ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;

aclrtContext owning_context(const Context &context) {
  aclrtContext owner = nullptr;
  std::int32_t ordinal = -1;
  check(aclrtGetCurrentContext(&owner), "read fused RMSNorm's CANN context");
  check(aclrtGetDevice(&ordinal), "read fused RMSNorm's active device");
  if (!owner || ordinal < 0 || static_cast<std::size_t>(ordinal) != context.device.index())
    throw std::invalid_argument("Ascend fused RMSNorm requires the owning CANN context on the prepared device");
  return owner;
}

class FusedRmsPlan final : public sdk::Implementation<Contract> {
public:
  FusedRmsPlan(const Context &context, const Contract::Args &args)
      : owner_(owning_context(context)), stream_(static_cast<aclrtStream>(context.stream)),
        submission_(args.input, args.residual, args.weight) {}

  ~FusedRmsPlan() override {
    aclrtContext caller = nullptr;
    const bool in_owner = aclrtGetCurrentContext(&caller) == ACL_SUCCESS && caller &&
                          (caller == owner_ || aclrtSetCurrentContext(owner_) == ACL_SUCCESS);
    submission_.release(in_owner);
    if (in_owner && caller != owner_)
      aclrtSetCurrentContext(caller);
  }

  Support binding_support(const Context &context) const override {
    aclrtContext current = nullptr;
    if (context.stream != stream_ || aclrtGetCurrentContext(&current) != ACL_SUCCESS ||
        current != owner_)
      return Support::No("Ascend fused RMSNorm requires its original stream and CANN context");
    return Support::Yes();
  }

  void execute(const Context &, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(stream_, args.input, args.residual, args.weight, attrs.epsilon);
  }

private:
  aclrtContext owner_;
  aclrtStream stream_;
  ascend::aclnn::FusedAddRmsNormSubmission<true> submission_;
};

bool has_row_layout(const Tensor &tensor) {
  if (tensor.stride(-1) != 1 ||
      tensor.stride(-2) < static_cast<Tensor::Stride>(tensor.size(-1)))
    return false;
  for (std::size_t axis = 0; axis + 2 < tensor.ndim(); ++axis) {
    const auto next_stride = tensor.stride(axis + 1);
    if (next_stride <= 0 || tensor.stride(axis) % next_stride ||
        tensor.stride(axis) / next_stride != static_cast<Tensor::Stride>(tensor.size(axis + 1)))
      return false;
  }
  return true;
}

struct ascend_aclnn_fused_add_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_fused_add_rms_norm::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.ascend.fused_add_rms_norm.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
        if (!ctx.stream || args.input.ndim() < 2 || !args.input.numel() ||
            !has_row_layout(args.input) || !has_row_layout(args.residual) ||
            (args.weight && args.weight->stride(0) != 1))
          return Support::No("Ascend fused RMSNorm requires a stream, nonempty uniformly strided rows and unit inner strides");
        return Support::Yes();
      },
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<FusedRmsPlan>(ctx, args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_fused_add_rms_norm)
