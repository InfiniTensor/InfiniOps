#include <infini/ops/contracts/addmm.h>

#include "gemm_submission.h"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using namespace infini::ops;
using Contract = contracts::Addmm;
using ascend::aclnn::check;
using ascend::aclnn::AddmmGemmSubmission;
constexpr auto device = Device::Type::kAscend;

aclrtContext active_context(const Context &context) {
  aclrtContext current = nullptr;
  std::int32_t ordinal = -1;
  if (context.device.type() != device || !context.stream ||
      aclrtGetCurrentContext(&current) != ACL_SUCCESS || !current ||
      aclrtGetDevice(&ordinal) != ACL_SUCCESS || ordinal < 0 ||
      static_cast<std::size_t>(ordinal) != context.device.index())
    return nullptr;
  return current;
}

Support supports(const Context &context, const Contract::Args &args,
                 const Contract::Attrs &attrs) {
#ifndef INFINIOPS_ASCEND_ADDMM_FULL_FP32
  return Support::No("Ascend FullFp32 Addmm qualification is not enabled in this build");
#else
  if (!attrs.full_fp32 || attrs.alpha != 1.f || attrs.beta != 1.f)
    return Support::No("Ascend Addmm requires FullFp32 and alpha=beta=1");
  if (args.input.ndim() != 2 || args.other.ndim() != 2 || args.out.ndim() != 2 ||
      args.bias.ndim() != 1)
    return Support::No("Ascend Addmm requires two matrices and a vector bias");
  const auto m = args.input.size(0), k = args.input.size(1), n = args.out.size(1);
  constexpr auto limit = std::numeric_limits<std::int32_t>::max();
  if (!m || !k || !n || m > limit || k > limit || n > limit ||
      args.other.size(0) != k || args.other.size(1) != n || args.out.size(0) != m ||
      args.bias.size(0) != n || args.bias.stride(0) != 1 ||
      args.input.stride(0) != static_cast<std::ptrdiff_t>(k) || args.input.stride(1) != 1 ||
      args.other.stride(0) != 1 || args.other.stride(1) != static_cast<std::ptrdiff_t>(k) ||
      args.out.stride(0) != static_cast<std::ptrdiff_t>(n) || args.out.stride(1) != 1)
    return Support::No("Ascend Addmm requires nonempty compact input/output and transposed compact weights");
  for (const auto *tensor : {&args.input, &args.other, &args.bias, &args.out})
    if (tensor->dtype() != DataType::kFloat32 || tensor->device() != context.device)
      return Support::No("Ascend Addmm requires matching FP32 tensors on the prepared device");
  const auto *soc = aclrtGetSocName();
  if (!soc || std::strcmp(soc, "Ascend910B2C") != 0 || !active_context(context))
    return Support::No("Ascend Addmm requires the qualified Ascend910B2C context and explicit stream");
  return Support::Yes();
#endif
}

class AddmmPlan final : public sdk::Implementation<Contract> {
 public:
  AddmmPlan(const Context &context, const Contract::Args &args)
      : owner_(active_context(context)), stream_(static_cast<aclrtStream>(context.stream)),
        worker_(std::this_thread::get_id()),
        submission_(args.bias, args.input, args.other, args.out, false, false, false, 1.f, 1.f) {
    try {
      if (!owner_ || !submission_.has_scalars())
        throw std::runtime_error("Ascend Addmm could not create its owning context or scalars");
      // Prepare from metadata, never from the first invocation's addresses.
      const auto tensors = submission_.bind(nullptr, nullptr, nullptr, nullptr);
      if (!tensors.self || !tensors.a || !tensors.b || !tensors.out)
        throw std::runtime_error("Ascend Addmm could not create tensor descriptors");
      check(submission_.query(tensors, &bytes_, &executor_), "query ACLNN Addmm workspace");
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

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    if (worker_ != std::this_thread::get_id() || context.stream != stream_ ||
        active_context(context) != owner_)
      throw std::invalid_argument("Ascend Addmm Plan requires its original worker, context and stream");
    if (failed_)
      throw std::runtime_error("Ascend Addmm Plan cannot be reused after an ACLNN failure");
    if (bytes_ && (!context.workspace || context.workspace_size_in_bytes < bytes_ ||
                  reinterpret_cast<std::uintptr_t>(context.workspace) % 512))
      throw std::invalid_argument("Ascend Addmm requires sufficient 512-byte-aligned workspace");
    const auto workspace = reinterpret_cast<std::uintptr_t>(context.workspace);
    for (const auto *tensor : {&args.bias, &args.input, &args.other, &args.out}) {
      const auto address = reinterpret_cast<std::uintptr_t>(tensor->data());
      if (!address || address % alignof(float))
        throw std::invalid_argument("Ascend Addmm requires nonnull float-aligned storage");
      const auto span = tensor->numel() * sizeof(float);
      if (bytes_ && (workspace <= address ? address - workspace < bytes_
                                          : workspace - address < span))
        throw std::invalid_argument("Ascend Addmm workspace must be disjoint from tensor storage");
    }
    try {
      auto *bias = const_cast<void *>(args.bias.data());
      auto *a = const_cast<void *>(args.input.data());
      auto *b = const_cast<void *>(args.other.data());
      auto *out = const_cast<void *>(args.out.data());
      const auto tensors = submission_.bind(bias, a, b, out);
      check(aclSetInputTensorAddr(executor_, 0, tensors.self, bias), "bind Addmm bias");
      check(aclSetInputTensorAddr(executor_, 1, tensors.a, a), "bind Addmm input");
      check(aclSetInputTensorAddr(executor_, 2, tensors.b, b), "bind Addmm weights");
      check(aclSetOutputTensorAddr(executor_, 0, tensors.out, out), "bind Addmm output");
      check(submission_.launch(stream_, bytes_ ? context.workspace : nullptr, bytes_, executor_),
            "submit ACLNN Addmm");
    } catch (...) {
      // Do not retry an executor or switch provider after a possible submit.
      failed_ = true;
      throw;
    }
  }

 private:
  void release_resources() noexcept {
    aclrtContext caller = nullptr;
    const bool had_context = aclrtGetCurrentContext(&caller) == ACL_SUCCESS && caller;
    const bool entered = owner_ &&
                         ((had_context && caller == owner_) ||
                          aclrtSetCurrentContext(owner_) == ACL_SUCCESS);
    const bool released = entered && (!executor_ || aclDestroyAclOpExecutor(executor_) == ACL_SUCCESS);
    if (!released && executor_)
      std::fprintf(stderr, "InfiniOps Addmm could not release its CANN executor; retaining its resources\n");
    executor_ = nullptr;
    submission_.release_descriptors(released);
    submission_.release_scalars(released);
    // CANN cannot restore a null current context. As with InfiniRT's device
    // guard, an initially unbound thread remains bound to the cleanup owner;
    // a previously selected context is restored. No context/device is reset.
    if (entered && had_context && caller != owner_ &&
        aclrtSetCurrentContext(caller) != ACL_SUCCESS)
      std::fputs("InfiniOps Addmm could not restore the caller's CANN context\n", stderr);
  }
  aclrtContext owner_;
  aclrtStream stream_;
  std::thread::id worker_;
  AddmmGemmSubmission submission_;
  std::uint64_t bytes_ = 0;
  aclOpExecutor *executor_ = nullptr;
  bool failed_ = false;
};

void register_addmm(sdk::Registry &registry) {
  const std::string id = "ascend.aclnn.addmm.f32";
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<AddmmPlan>(context, args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(ascend_aclnn_addmm, register_addmm)
