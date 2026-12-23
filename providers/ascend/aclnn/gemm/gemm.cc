#include <infini/ops/contracts/gemm.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Gemm;
using ascend::aclnn::check;
using ascend::aclnn::GemmSubmission;
constexpr auto device = Device::Type::kAscend;

aclrtContext owning_context(const Context &context) {
  aclrtContext owner = nullptr;
  std::int32_t ordinal = -1;
  check(aclrtGetCurrentContext(&owner), "read GEMM's CANN context");
  check(aclrtGetDevice(&ordinal), "read GEMM's active device");
  if (!owner || ordinal < 0 || static_cast<std::size_t>(ordinal) != context.device.index())
    throw std::invalid_argument("Ascend GEMM requires the owning CANN context on the prepared device");
  return owner;
}

class GemmPlan final : public sdk::Kernel<Contract> {
public:
  GemmPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : owner_(owning_context(context)), stream_(static_cast<aclrtStream>(context.stream)),
        submission_(args.a, args.b, args.y, attrs.trans_a.value_or(0),
                    attrs.trans_b.value_or(0), args.y.ndim() == 3, attrs.alpha.value_or(1.0f)) {
    if (!submission_.has_scalars())
      throw std::runtime_error("Ascend GEMM could not create coefficient scalars");
  }

  ~GemmPlan() override {
    aclrtContext caller = nullptr;
    const bool in_owner = aclrtGetCurrentContext(&caller) == ACL_SUCCESS && caller &&
                          (caller == owner_ || aclrtSetCurrentContext(owner_) == ACL_SUCCESS);
    const bool can_release = in_owner &&
                             (!executor_ || aclDestroyAclOpExecutor(executor_) == ACL_SUCCESS);
    submission_.release_descriptors(can_release);
    submission_.release_scalars(can_release);
    if (in_owner && caller != owner_)
      aclrtSetCurrentContext(caller);
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    aclrtContext current = nullptr;
    if (context.stream != stream_ || aclrtGetCurrentContext(&current) != ACL_SUCCESS ||
        current != owner_)
      throw std::invalid_argument("Ascend GEMM plan requires its original stream and CANN context");
    if (!executor_) {
      // Use unbound descriptors to avoid sharing an address-keyed CANN
      // executor with an older compatibility slot in the same process.
      const auto tensors = submission_.bind(nullptr, nullptr, nullptr);
      if (!tensors.self || !tensors.a || !tensors.b || !tensors.out)
        throw std::runtime_error("Ascend GEMM could not create its tensor descriptors");
      aclOpExecutor *executor = nullptr;
      check(submission_.query(tensors, &bytes_, &executor), "query ACLNN GEMM workspace");
      if (!executor)
        throw std::runtime_error("Ascend GEMM returned no executor");
      check(aclSetAclOpExecutorRepeatable(executor), "enable ACLNN GEMM executor reuse");
      executor_ = executor;
    }
    auto *a = const_cast<void *>(args.a.data());
    auto *b = const_cast<void *>(args.b.data());
    auto *y = const_cast<void *>(args.y.data());
    const auto tensors = submission_.bind(a, b, y);
    check(aclSetInputTensorAddr(executor_, 0, tensors.self, y), "bind GEMM beta-zero input");
    check(aclSetInputTensorAddr(executor_, 1, tensors.a, a), "bind GEMM left matrix");
    check(aclSetInputTensorAddr(executor_, 2, tensors.b, b), "bind GEMM right matrix");
    check(aclSetOutputTensorAddr(executor_, 0, tensors.out, y), "bind GEMM output");
    check(submission_.launch(stream_, bytes_, executor_), "submit ACLNN GEMM");
  }

private:
  aclrtContext owner_;
  aclrtStream stream_;
  GemmSubmission submission_;
  std::uint64_t bytes_ = 0;
  aclOpExecutor *executor_ = nullptr;
};

Support supports(const Context &context, const Contract::Args &args,
                 const Contract::Attrs &attrs) {
  if (!context.stream || attrs.full_fp32)
    return Support::No("Ascend GEMM requires an explicit stream and default precision");
  const auto dtype = args.y.dtype();
  if (args.a.dtype() != dtype || args.b.dtype() != dtype ||
      (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 &&
       dtype != DataType::kBFloat16))
    return Support::No("Ascend GEMM requires matching FP32, FP16 or BF16 operands and output");
  if (args.y.ndim() == 2 && args.a.ndim() == 2 && args.b.ndim() == 2)
    return Support::Yes();
  if (args.y.ndim() == 3 && args.a.ndim() == 3 && args.b.ndim() == 3 &&
      args.a.size(0) == args.y.size(0) && args.b.size(0) == args.y.size(0))
    return Support::Yes();
  return Support::No("Ascend batched GEMM requires an explicit matrix for each operand and batch");
}

void register_gemm(sdk::Registry &registry) {
  const std::string id = std::string("pilot.ascend.gemm.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<GemmPlan>(context, args, attrs);
      }, device});
#ifndef INFINIOPS_BUILDING_LIBRARY
  // Standalone source attachments have no product recipe.
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(ascend_aclnn_gemm, register_gemm)
