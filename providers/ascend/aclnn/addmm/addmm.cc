#include <infini/ops/contracts/addmm.h>

#include "gemm_submission.h"
#include "../../../common/workspace.h"

#ifdef INFINIOPS_ASCEND_ADDMM_CANN91
#include "../../common/stream_binding.h"
#include <aclnnop/aclnn_zero.h>
#else
#include "../../common/stream_context.h"
#endif

#include <cstdio>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using namespace infini::ops;
using Contract = contracts::Addmm;
using ascend::aclnn::check;
using ascend::aclnn::AddmmGemmSubmission;
constexpr auto device = Device::Type::kAscend;

#ifdef INFINIOPS_ASCEND_ADDMM_CANN91
using Binding = ascend::cann91::Binding;
#else
using Binding = ascend::StreamBinding<nullptr>;
#endif

Support supports(const Context &context, const Contract::Args &args,
                 const Contract::Attrs &attrs) {
#ifndef INFINIOPS_ASCEND_ADDMM_FULL_FP32
  return Support::No("Ascend FullFp32 Addmm qualification is not enabled in this build");
#else
  const auto m = args.input.size(0), k = args.input.size(1), n = args.out.size(1);
  constexpr auto limit = std::numeric_limits<std::int32_t>::max();
  if (m > limit || k > limit || n > limit)
    return Support::No("Ascend Addmm dimensions exceed int32");
#ifndef INFINIOPS_ASCEND_ADDMM_CANN91
  // Only the original compact, unit-coefficient route is qualified on CANN 8.2.
  if (!attrs.full_fp32 || attrs.alpha != 1.f || attrs.beta != 1.f)
    return Support::No("Ascend Addmm requires FullFp32 and alpha=beta=1");
  if (!m || !k || !n || args.bias.ndim() != 1 || args.bias.size(0) != n ||
      args.bias.stride(0) != 1 ||
      args.input.stride(0) != static_cast<std::ptrdiff_t>(k) || args.input.stride(1) != 1 ||
      args.other.stride(0) != 1 || args.other.stride(1) != static_cast<std::ptrdiff_t>(k) ||
      args.out.stride(0) != static_cast<std::ptrdiff_t>(n) || args.out.stride(1) != 1)
    return Support::No("Ascend Addmm requires nonempty compact input/output and transposed compact weights");
#else
  (void)attrs;
#endif
  for (const auto *tensor : {&args.input, &args.other, &args.bias, &args.out})
    if (tensor->dtype() != DataType::kFloat32 || tensor->device() != context.device)
      return Support::No("Ascend Addmm requires matching FP32 tensors on the prepared device");
  if (!Binding::current(context).owner)
    return Support::No("Ascend Addmm requires the qualified Ascend910B2C context and explicit stream");
  return Support::Yes();
#endif
}

class AddmmPlan final : public sdk::Implementation<Contract> {
 public:
  AddmmPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : binding_(Binding::require(context)), worker_(std::this_thread::get_id()) {
    // Empty tensors may carry arbitrary strides. Avoid creating descriptors
    // for empty outputs and canonicalize the two zero-K matrices.
    if (!args.out.numel()) return;
    const bool no_product = attrs.alpha == 0.f || !args.input.size(1);
    // Never expose ignored inputs to ACLNN, even for layout conversion.
    // Reuse GEMM's self=out convention for beta=0.
    submission_.emplace(attrs.beta == 0.f ? args.out : args.bias,
                        no_product ? empty_matrix(args.input, args.input.size(0), 0) : args.input,
                        no_product ? empty_matrix(args.other, 0, args.other.size(1)) : args.other,
                        args.out, false, false, false, attrs.alpha, attrs.beta);
    try {
      if (!submission_->has_scalars())
        throw std::runtime_error("Ascend Addmm could not create its scalars");
      // Prepare from metadata, never from the first invocation's addresses.
      const auto tensors = submission_->bind(nullptr, nullptr, nullptr, nullptr);
      if (!tensors.self || !tensors.a || !tensors.b || !tensors.out)
        throw std::runtime_error("Ascend Addmm could not create tensor descriptors");
#ifdef INFINIOPS_ASCEND_ADDMM_CANN91
      // A disabled product and zero beta must not propagate NaNs from any
      // input. ACLNN Addmm may still read bias in this case.
      zero_ = no_product && attrs.beta == 0.f;
      if (zero_)
        check(aclnnInplaceZeroGetWorkspaceSize(tensors.out, &bytes_, &executor_),
              "query ACLNN Addmm zero workspace");
      else
#endif
        check(submission_->query(tensors, &bytes_, &executor_), "query ACLNN Addmm workspace");
      if (!executor_ || bytes_ > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("Ascend Addmm returned an invalid executor or workspace size");
      check(aclSetAclOpExecutorRepeatable(executor_), "enable ACLNN Addmm executor reuse");
    } catch (...) {
      release_resources();
      throw;
    }
  }
  ~AddmmPlan() noexcept override { release_resources(); }
  bool capture_safe() const override { return false; }
  std::size_t workspace_size_in_bytes() const override { return static_cast<std::size_t>(bytes_); }

  Support binding_support(const Context &context) const override {
    const auto current = Binding::current(context);
    if (worker_ != std::this_thread::get_id() || current.owner != binding_.owner ||
        current.stream != binding_.stream || current.stream_id != binding_.stream_id)
      return Support::No("Ascend Addmm Plan requires its original worker, context and stream");
    return Support::Yes();
  }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) override {
    if (failed_)
      throw std::runtime_error("Ascend Addmm Plan cannot be reused after an ACLNN failure");
    if (!submission_) return;
    provider_detail::check_workspace(context, bytes_, 512, {&args.bias, &args.out,
        args.input.numel() ? &args.input : nullptr, args.other.numel() ? &args.other : nullptr});
    try {
      auto *out = const_cast<void *>(args.out.data());
      auto *bias = attrs.beta == 0.f ? out : const_cast<void *>(args.bias.data());
      const bool no_product = attrs.alpha == 0.f || !args.input.size(1);
      auto *a = no_product ? nullptr : const_cast<void *>(args.input.data());
      auto *b = no_product ? nullptr : const_cast<void *>(args.other.data());
      const auto tensors = submission_->bind(bias, a, b, out);
#ifdef INFINIOPS_ASCEND_ADDMM_CANN91
      if (zero_) {
        check(aclSetInputTensorAddr(executor_, 0, tensors.out, out), "bind Addmm zero destination");
        check(aclnnInplaceZero(bytes_ ? context.workspace : nullptr, bytes_, executor_, binding_.stream),
              "submit ACLNN Addmm zero");
        return;
      }
#endif
      check(aclSetInputTensorAddr(executor_, 0, tensors.self, bias), "bind Addmm bias");
      check(aclSetInputTensorAddr(executor_, 1, tensors.a, a), "bind Addmm input");
      check(aclSetInputTensorAddr(executor_, 2, tensors.b, b), "bind Addmm weights");
      check(aclSetOutputTensorAddr(executor_, 0, tensors.out, out), "bind Addmm output");
      check(submission_->launch(binding_.stream, bytes_ ? context.workspace : nullptr, bytes_, executor_),
            "submit ACLNN Addmm");
    } catch (...) {
      // Do not retry an executor or switch provider after a possible submit.
      failed_ = true;
      throw;
    }
  }

 private:
  static Tensor empty_matrix(const Tensor &matrix, std::size_t rows, std::size_t cols) {
    return Tensor(nullptr, {rows, cols}, matrix.dtype(), matrix.device());
  }

  void release_resources() noexcept {
    if (!submission_) return;
    const auto owner = binding_.owner;
    aclrtContext caller = nullptr;
    const bool had_context = aclrtGetCurrentContext(&caller) == ACL_SUCCESS && caller;
    const bool entered = owner &&
                         ((had_context && caller == owner) ||
                          aclrtSetCurrentContext(owner) == ACL_SUCCESS);
    const bool released = entered && (!executor_ || aclDestroyAclOpExecutor(executor_) == ACL_SUCCESS);
    if (!released && executor_)
      std::fprintf(stderr, "InfiniOps Addmm could not release its CANN executor; retaining its resources\n");
    executor_ = nullptr;
    submission_->release_descriptors(released);
    submission_->release_scalars(released);
    // CANN cannot restore a null current context. As with InfiniRT's device
    // guard, an initially unbound thread remains bound to the cleanup owner;
    // a previously selected context is restored. No context/device is reset.
    if (entered && had_context && caller != owner &&
        aclrtSetCurrentContext(caller) != ACL_SUCCESS)
      std::fputs("InfiniOps Addmm could not restore the caller's CANN context\n", stderr);
  }
  Binding binding_;
  std::thread::id worker_;
  std::optional<AddmmGemmSubmission> submission_;
  std::uint64_t bytes_ = 0;
  aclOpExecutor *executor_ = nullptr;
#ifdef INFINIOPS_ASCEND_ADDMM_CANN91
  bool zero_ = false;
#endif
  bool failed_ = false;
};

struct ascend_aclnn_addmm final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_addmm::publish(sdk::Registry &registry) {
  const std::string id = "ascend.aclnn.addmm.f32";
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<AddmmPlan>(context, args, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_addmm)
