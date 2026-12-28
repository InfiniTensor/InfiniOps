#include <infini/ops/contracts/gemm.h>

#include "submission.h"
#include "../copy/submission.h"
#ifdef INFINIOPS_ASCEND_GEMM_D72
#include "packed_scores.h"
#endif
#include <type_traits>
#include <cmath>
#include <cstring>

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

template <class Submission> class MatrixPlan final : public sdk::Implementation<Contract> {
public:
  MatrixPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : owner_(owning_context(context)), stream_(static_cast<aclrtStream>(context.stream)),
        submission_(args.a, args.b, args.y, attrs.trans_a.value_or(0),
                    attrs.trans_b.value_or(0), args.y.ndim() == 3, attrs.alpha.value_or(1.0f)) {
    if (!submission_.has_scalars())
      throw std::runtime_error("Ascend GEMM could not create coefficient scalars");
  }

  ~MatrixPlan() override {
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
    constexpr bool with_self = std::is_same_v<Submission, GemmSubmission>;
    if constexpr (with_self)
      check(aclSetInputTensorAddr(executor_, 0, tensors.self, y), "bind GEMM beta-zero input");
    check(aclSetInputTensorAddr(executor_, with_self ? 1 : 0, tensors.a, a), "bind GEMM left matrix");
    check(aclSetInputTensorAddr(executor_, with_self ? 2 : 1, tensors.b, b), "bind GEMM right matrix");
    check(aclSetOutputTensorAddr(executor_, 0, tensors.out, y), "bind GEMM output");
    check(submission_.launch(stream_, bytes_, executor_, &context), "submit ACLNN GEMM");
  }

private:
  aclrtContext owner_;
  aclrtStream stream_;
  Submission submission_;
  std::uint64_t bytes_ = 0;
  aclOpExecutor *executor_ = nullptr;
};

using GemmPlan = MatrixPlan<GemmSubmission>;

// [4096,1152]^T @ [4096,4304]. Materialize only the smaller operand.
// The transpose is a bitwise copy. The reduction still runs as a single
// KEEP_DTYPE Addmm over the original K, with no partial BF16 output.
class VisionWeightGradient final : public sdk::Implementation<Contract> {
  static Args packed(const Args &args, void *data) {
    return {Tensor(data, {1152, 4096}, args.a.dtype(), args.a.device()), args.b, args.y};
  }

  aclrtContext owner_;
  aclrtStream stream_;
  ascend::aclnn::EagerWorkspace packed_input_;
  GemmPlan direct_, contiguous_;

public:
  static bool matches(const Args &args, const Attrs &attrs) {
    if (args.a.ndim() != 2 || args.b.ndim() != 2 || args.y.ndim() != 2 ||
        args.a.dtype() != DataType::kBFloat16 || args.a.size(0) != 1152 ||
        args.a.size(1) != 4096 || args.b.size(1) != 4304 ||
        args.a.stride(0) != 1 || args.a.stride(1) != 1152 ||
        !args.b.IsContiguous() || !args.y.IsContiguous() ||
        attrs.trans_a.value_or(0) || attrs.trans_b.value_or(0) ||
        attrs.alpha.value_or(1.f) != 1.f)
      return false;
    const auto *soc = aclrtGetSocName();
    std::int32_t major, minor, patch;
    return soc && std::strcmp(soc, "Ascend910B2C") == 0 &&
           aclrtGetVersion(&major, &minor, &patch) == ACL_SUCCESS &&
           major == 1 && minor == 17 && patch == 0;
  }

  VisionWeightGradient(const Context &ctx, const Args &args, const Attrs &attrs)
      : owner_(owning_context(ctx)), stream_(static_cast<aclrtStream>(ctx.stream)),
        direct_(ctx, args, attrs), contiguous_(ctx, packed(args, nullptr), attrs) {}

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    const auto addresses = reinterpret_cast<std::uintptr_t>(args.a.data()) |
                           reinterpret_cast<std::uintptr_t>(args.b.data()) |
                           reinterpret_cast<std::uintptr_t>(args.y.data());
    if (addresses % 32)
      return direct_.execute(ctx, args, attrs);
    if (ctx.stream != stream_ || owning_context(ctx) != owner_)
      throw std::invalid_argument("Ascend GEMM packing requires the original stream and context");
    // A separate stream-local slot survives scratch use by both ACLNN calls.
    // Always refresh it, even when the bound source address did not change.
    const auto next = packed(args, packed_input_.get(ctx, 1152 * 4096 * 2, "gemm.vision.left"));
    ascend::aclnn::CopyExecution<true> copy(args.a, next.a);
    copy.run(stream_, args.a, next.a, &ctx);
    contiguous_.execute(ctx, next, attrs);
  }
};

// Reuse a rank-two executor and rebind addresses for broadcast batches.
// The descriptor for a shared matrix never acquires an artificial batch stride.
class BroadcastGemm final : public sdk::Implementation<Contract> {
  static Tensor slice(const Tensor &t, std::size_t i) {
    if (t.ndim() == 2) return t;
    auto *base = static_cast<char *>(const_cast<void *>(t.data()));
    if (base && t.size(0) > 1) base += i * t.stride(0) * t.element_size();
    return Tensor(base, {t.size(1), t.size(2)}, t.dtype(), t.device());
  }
  static Args matrix(const Args &a, std::size_t i) {
    return {slice(a.a, i), slice(a.b, i), slice(a.y, i)};
  }
  GemmPlan plan_;
public:
  BroadcastGemm(const Context &c, const Args &a, const Attrs &v) : plan_(c, matrix(a, 0), v) {}
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    for (std::size_t i = 0; i < a.y.size(0); ++i)
      plan_.execute(c, matrix(a, i), v);
  }
};

bool broadcast_batch(const Contract::Args &a) {
  return a.y.ndim() == 3 && (a.a.ndim() == 2 || a.b.ndim() == 2 ||
      a.a.size(0) != a.y.size(0) || a.b.size(0) != a.y.size(0));
}

Support supports(const Context &context, const Contract::Args &args,
                 const Contract::Attrs &attrs) {
  // Permission to use reduced accumulation never requires us to lower precision.
  // The ACLNN plan does not expose a switch to forbid split K.
  if (!attrs.allow_split_k)
    return Support::No("Ascend GEMM cannot guarantee a split-K-free submission");
  if (!context.stream)
    return Support::No("Ascend GEMM requires an explicit stream");
  const auto dtype = args.y.dtype();
  if (args.a.dtype() != dtype || args.b.dtype() != dtype ||
      (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 &&
       dtype != DataType::kBFloat16))
    return Support::No("Ascend GEMM requires matching FP32, FP16 or BF16 operands and output");
  if (attrs.full_fp32) {
#ifdef INFINIOPS_ASCEND_GEMM_FULL_FP32
    // KEEP_DTYPE (mode 0) is unchanged. Qualify the deployed A2 path without
    // weakening the caller's precision policy or enabling untested layouts.
    const auto *soc = aclrtGetSocName();
    if (!soc || std::strcmp(soc, "Ascend910B2C") != 0)
      return Support::No("Ascend FullFp32 GEMM requires the qualified Ascend910B2C device");
    // Baddbmm uses the same KEEP_DTYPE policy. Require dense, independent
    // batches here so the consumer can pack broadcast or interleaved views.
    if (args.y.ndim() == 3) {
      if (dtype != DataType::kFloat32 || args.a.ndim() != 3 || args.b.ndim() != 3 ||
          args.a.size(0) != args.y.size(0) || args.b.size(0) != args.y.size(0) ||
          !args.a.IsContiguous() || !args.b.IsContiguous() || !args.y.IsContiguous() ||
          !std::isfinite(attrs.alpha.value_or(1.0f)) || attrs.trans_a.value_or(0) != 0 ||
          attrs.trans_b.value_or(0) != 0)
        return Support::No("Ascend FullFp32 batched GEMM requires dense FP32 batches and finite alpha");
      return Support::Yes();
    }
    if (dtype != DataType::kFloat32 || args.a.ndim() != 2 || args.b.ndim() != 2 ||
        args.y.ndim() != 2 || attrs.alpha.value_or(1.0f) != 1.0f ||
        attrs.trans_a.value_or(0) != 0 || attrs.trans_b.value_or(0) != 0 ||
        !args.y.IsContiguous())
      return Support::No("Ascend FullFp32 GEMM requires rank-two FP32, alpha=1, view transposes and contiguous output");
    const auto compact_matrix = [](const Tensor &tensor) {
      return tensor.IsContiguous() ||
             (tensor.strides()[0] == 1 &&
              tensor.strides()[1] == static_cast<std::int64_t>(tensor.size(0)));
    };
    // sum/mean backward can supply one read-only scalar expanded to a matrix.
    // Only this fully uniform left operand was qualified; general broadcasts
    // and a stride-zero right operand remain outside this opt-in domain.
    const bool uniform_left = args.a.strides()[0] == 0 && args.a.strides()[1] == 0;
    if ((!compact_matrix(args.a) && !uniform_left) || !compact_matrix(args.b))
      return Support::No("Ascend FullFp32 GEMM requires compact matrices or a uniform left operand");
#else
    return Support::No("Ascend FullFp32 GEMM qualification is not enabled in this provider build");
#endif
  }
  if (args.y.ndim() == 2 && args.a.ndim() == 2 && args.b.ndim() == 2)
    return Support::Yes();
  if (args.y.ndim() == 3 && args.a.ndim() == 3 && args.b.ndim() == 3 &&
      args.a.size(0) == args.y.size(0) && args.b.size(0) == args.y.size(0))
    return Support::Yes();
  if (broadcast_batch(args) && args.y.numel() && args.y.size(0) <= 256 &&
      args.a.IsContiguous() && args.b.IsContiguous() && args.y.IsContiguous())
    return Support::Yes();
  return Support::No("Ascend GEMM requires explicit matrices or small dense broadcast batches");
}

struct ascend_aclnn_gemm final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_gemm::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.ascend.gemm.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        if (VisionWeightGradient::matches(args, attrs))
          return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<VisionWeightGradient>(context, args, attrs));
#ifdef INFINIOPS_ASCEND_GEMM_D72
        using Scores = ascend::aclnn::PackedScores;
        if (Scores::matches(args, attrs))
          return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<MatrixPlan<Scores>>(context, args, attrs));
#endif
        if (broadcast_batch(args))
          return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<BroadcastGemm>(context, args, attrs));
        return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<GemmPlan>(context, args, attrs));
      }, device});
#ifndef INFINIOPS_BUILDING_LIBRARY
  // Standalone source attachments have no product recipe.
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_gemm)
