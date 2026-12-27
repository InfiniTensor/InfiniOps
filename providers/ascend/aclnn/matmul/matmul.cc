#include <infini/ops/contracts/matmul.h>

#include "../common/f43/backend.h"
#include "submission.h"

#include <memory>
#include <optional>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Matmul;
using Backend = ascend::aclnn::FrozenTensorBackend;
constexpr auto device = Device::Type::kAscend;

aclrtContext owning_context(const Context &context) {
  aclrtContext owner = nullptr;
  std::int32_t ordinal = -1;
  ascend::aclnn::check(aclrtGetCurrentContext(&owner), "read Matmul's CANN context");
  ascend::aclnn::check(aclrtGetDevice(&ordinal), "read Matmul's active device");
  if (!owner || ordinal != context.device.index())
    throw std::invalid_argument("Ascend Matmul requires the owning CANN context on the prepared device");
  return owner;
}

class MatmulPlan final : public sdk::Implementation<Contract> {
public:
  MatmulPlan(const Context &context, const Contract::Args &args)
      : owner_(owning_context(context)), stream_(static_cast<aclrtStream>(context.stream)),
        execution_(std::in_place, args.input, args.other, args.out) {}

  ~MatmulPlan() override {
    aclrtContext caller = nullptr;
    const bool in_owner = aclrtGetCurrentContext(&caller) == ACL_SUCCESS && caller &&
                          (caller == owner_ || aclrtSetCurrentContext(owner_) == ACL_SUCCESS);
    if (!in_owner)
      execution_->detach_descriptors();
    execution_.reset();
    if (in_owner && caller != owner_)
      aclrtSetCurrentContext(caller);
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    aclrtContext current = nullptr;
    if (context.stream != stream_ || aclrtGetCurrentContext(&current) != ACL_SUCCESS || current != owner_)
      throw std::invalid_argument("Ascend Matmul plan requires its original stream and CANN context");
    execution_->run_with_workspace(stream_, [&](std::uint64_t bytes) -> void * {
      if (!bytes) return nullptr;
      if (eager_.bind(context, bytes, 32)) return eager_.data();
      return Backend::workspace(stream_, bytes).buf;
    }, args.input, args.other, args.out);
  }

private:
  using Execution = ascend::aclnn::DescriptorExecution<ascend::aclnn::MatmulSubmission<Backend>, false>;
  PlanScratch eager_;
  aclrtContext owner_;
  aclrtStream stream_;
  std::optional<Execution> execution_;
};

Support supports(const Context &context, const Contract::Args &args,
                 const Contract::Attrs &attrs) {
  if (!context.stream || attrs.full_fp32)
    return Support::No("Ascend Matmul requires an explicit stream and default precision");
  const auto dtype = args.input.dtype();
  if (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16)
    return Support::No("Ascend Matmul requires FP32, FP16 or BF16 storage");
  for (const auto *tensor : {&args.input, &args.other, &args.out}) {
    if (tensor->ndim() != 2 || !tensor->IsContiguous())
      return Support::No("Ascend Matmul requires contiguous rank-two views");
  }
  return Support::Yes();
}

struct ascend_aclnn_matmul final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_matmul::publish(sdk::Registry &registry) {
  const auto id = std::string("ascend.aclnn.matmul:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<MatmulPlan>(context, args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_matmul)
