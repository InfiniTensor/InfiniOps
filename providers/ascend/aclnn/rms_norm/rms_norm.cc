#include <infini/ops/contracts/rms_norm.h>

#include "../common/native_backend.h"
#include "submission.h"

#include <optional>

namespace {
using namespace infini::ops;
using Contract = contracts::RmsNorm;
using ascend::aclnn::check;
using ascend::aclnn::RmsRows;
constexpr auto device = Device::Type::kAscend;

aclrtContext owning_context(const Context &context) {
  aclrtContext owner = nullptr;
  std::int32_t ordinal = -1;
  check(aclrtGetCurrentContext(&owner), "read RMSNorm's CANN context");
  check(aclrtGetDevice(&ordinal), "read RMSNorm's active device");
  if (!owner || ordinal < 0 || static_cast<std::size_t>(ordinal) != context.device.index())
    throw std::invalid_argument("Ascend RMSNorm requires the owning CANN context on the prepared device");
  return owner;
}

class RmsNormPlan final : public sdk::Implementation<Contract> {
public:
  RmsNormPlan(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs)
      : owner_(owning_context(ctx)), stream_(static_cast<aclrtStream>(ctx.stream)) {
    if (args.input.numel())
      submission_.emplace(args.input, args.weight, args.out, attrs.eps,
                          RmsRows{Tensor::Shape(args.input.shape()), Tensor::Strides(args.input.strides())},
                          RmsRows{Tensor::Shape(args.out.shape()), Tensor::Strides(args.out.strides())});
  }

  ~RmsNormPlan() override {
    if (!submission_)
      return;
    aclrtContext caller = nullptr;
    const bool in_owner = aclrtGetCurrentContext(&caller) == ACL_SUCCESS && caller &&
                          (caller == owner_ || aclrtSetCurrentContext(owner_) == ACL_SUCCESS);
    submission_->release(in_owner);
    if (in_owner && caller != owner_)
      aclrtSetCurrentContext(caller);
  }

  void execute(const Context &ctx, const Contract::Args &args,
               const Contract::Attrs &) override {
    aclrtContext current = nullptr;
    if (ctx.stream != stream_ || aclrtGetCurrentContext(&current) != ACL_SUCCESS ||
        current != owner_)
      throw std::invalid_argument("Ascend RMSNorm requires its original stream and CANN context");
    if (submission_)
      submission_->run(stream_, args.input, args.weight, args.out);
  }

private:
  aclrtContext owner_;
  aclrtStream stream_;
  std::optional<ascend::aclnn::RmsNormSubmission<true, true>> submission_;
};

bool floating_dtype(DataType dtype) {
  return dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 ||
         dtype == DataType::kFloat32;
}

struct ascend_aclnn_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_rms_norm::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.ascend.rms_norm.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
        if (!ctx.stream || !floating_dtype(args.input.dtype()) || !floating_dtype(args.weight.dtype()))
          return Support::No("Ascend RMSNorm requires an explicit stream and FP16, BF16 or FP32 storage");
        return Support::Yes();
      },
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<RmsNormPlan>(ctx, args, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_rms_norm)
