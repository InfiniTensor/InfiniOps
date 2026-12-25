#include <infini/ops/contracts/vocab_cross_entropy.h>
#include <infini/ops/contracts/vocab_cross_entropy_backward.h>

#include "../common/first_query_guard.h"
#include "../common/launch.h"
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_amax.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_clamp.h>
#include <aclnnop/aclnn_exp.h>
#include <aclnnop/aclnn_fill_scalar.h>
#include <aclnnop/aclnn_gather.h>
#include <aclnnop/aclnn_log.h>
#include <aclnnop/aclnn_masked_fill_scalar.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_ne_tensor.h>
#include <aclnnop/aclnn_reciprocal.h>
#include <aclnnop/aclnn_reduce_sum.h>
#include <aclnnop/aclnn_scatter_add.h>
#include <aclnnop/aclnn_sub.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
using ascend::AclTensorCache;
using ascend::aclnn::bind;
using ascend::aclnn::check;
using Forward = contracts::VocabCrossEntropy;
using Backward = contracts::VocabCrossEntropyBackward;
constexpr auto device = Device::Type::kAscend;
constexpr std::size_t alignment = 256;

ascend::aclnn::FirstQueryGuard first_query;

[[noreturn]] void uncertain(const char *name, long long status) noexcept {
  std::fprintf(stderr, "Ascend vocabulary cross entropy cannot safely release after %s: %lld\n", name, status);
  std::terminate();
}

bool active(const Context &ctx) {
  first_query.check();
  int ordinal = -1;
  return ctx.device.type() == device && ctx.stream && ctx.acquire_workspace &&
         aclrtGetDevice(&ordinal) == ACL_SUCCESS && ordinal == ctx.device.index();
}

using Scalar = std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)>;

// Clamp is the first submission in both directions. An ambiguous first
// executor may still borrow all four descriptors, including its bounds.
struct FirstClamp {
  AclTensorCache &labels, &safe;
  Scalar &zero, &last;
  void release() noexcept {
    labels.release();
    safe.release();
    zero.release();
    last.release();
  }
};

// Only temporaries shared by multiple ACLNN stages occupy the plan workspace.
// All one-shot executors use a distinct stream-ordered lease from the caller.
class Submit {
public:
  Submit(const Context &ctx, FirstClamp clamp) : ctx_(ctx), clamp_(clamp) {}

  template <auto Query, auto Run, class... Args>
  void call(const char *name, Args... args) {
    auto lock = submitted_ ? std::unique_lock<std::mutex>{} : first_query.enter();
    std::uint64_t bytes = 0;
    aclOpExecutor *raw = nullptr;
    const auto status = Query(args..., &bytes, &raw);
    // A one-shot executor is consumed by Run. Never destroy or retry it.
    if (status != ACL_SUCCESS && raw) {
      if (submitted_) uncertain(name, status);
      char reason[96];
      std::snprintf(reason, sizeof(reason), "%s query failed: %lld", name, static_cast<long long>(status));
      first_query.retire_prepared(reason, clamp_);
    }
    check(status, name);
    if (!raw)
      throw std::runtime_error(std::string(name) + " did not return an executor");
    if (bytes > scratch_.size_in_bytes) {
      try {
        scratch_ = ctx_.acquire_workspace(bytes);
        if (!scratch_.data || scratch_.size_in_bytes < bytes)
          throw std::runtime_error("Ascend vocabulary cross entropy received a short lease");
      } catch (const std::exception &error) {
        if (submitted_) uncertain(error.what(), -1);
        first_query.retire_prepared(error.what(), clamp_);
      } catch (...) {
        if (submitted_) uncertain("workspace allocation", -1);
        first_query.retire_prepared("ACLNN workspace allocation failed", clamp_);
      }
    }
    const auto stream = static_cast<aclrtStream>(ctx_.stream);
    const auto result = Run(scratch_.data.get(), bytes, raw, stream);
    if (result != ACL_SUCCESS) {
      if (submitted_) uncertain(name, result);
      // Run may have enqueued work even on error. Drain before unwinding.
      const auto drained = aclrtSynchronizeStream(stream);
      if (drained != ACL_SUCCESS) uncertain("stream drain", drained);
      first_query.retire_submission(name, result, clamp_);
    }
    submitted_ = true;
  }

private:
  const Context &ctx_;
  FirstClamp clamp_;
  bool submitted_ = false;
  WorkspaceLease scratch_;
};

template <class T> Scalar scalar(T value, aclDataType type) {
  Scalar result(aclCreateScalar(&value, type), aclDestroyScalar);
  if (!result)
    throw std::runtime_error("Ascend vocabulary cross entropy could not create a scalar");
  return result;
}

template <class Contract> class Plan final : public sdk::Implementation<Contract> {
  using Args = typename Contract::Args;
  static constexpr bool backward = std::is_same_v<Contract, Backward>;

public:
  explicit Plan(const Args &a)
      : rows_(a.logits.size(0)), width_(a.logits.size(1)),
        fp32_(a.logits.dtype() == DataType::kFloat32),
        logits_(a.logits), labels_({rows_, 1}, ACL_INT64, nullptr),
        safe_({rows_, 1}, ACL_INT64, nullptr), invalid_({rows_, 1}, ACL_BOOL, nullptr),
        maxima_({rows_, 1}, ACL_FLOAT, nullptr), inverse_({rows_, 1}, ACL_FLOAT, nullptr),
        loss_({rows_, 1}, ACL_FLOAT, nullptr), column_({rows_, 1}, ACL_FLOAT, nullptr),
        matrix_({rows_, width_}, ACL_FLOAT, nullptr), gradient_({rows_, width_}, ACL_FLOAT, nullptr),
        last_(scalar(width_ - 1, ACL_INT64)) {
    if (!axis_)
      throw std::runtime_error("Ascend vocabulary cross entropy could not create a reduction axis");
    if constexpr (backward)
      output_ = AclTensorCache(a.grad_logits);
    bytes_ = aligned(rows_ * sizeof(std::int64_t)) + aligned(rows_) + aligned(rows_ * sizeof(float))
             + aligned(a.logits.numel() * sizeof(float)) * (backward && !fp32_ ? 2 : 1);
  }

  std::size_t workspace_size_in_bytes() const override { return bytes_; }

  void execute(const Context &ctx, const Args &a, const typename Contract::Attrs &) override {
    if (!rows_)
      return;
    if (!active(ctx) || reinterpret_cast<std::uintptr_t>(ctx.workspace) % alignment)
      throw std::invalid_argument("Ascend vocabulary cross entropy requires its device stream and aligned workspace");
    Tensor workspace(ctx.workspace, {bytes_ / sizeof(float)}, DataType::kFloat32, ctx.device);
    if (!disjoint(workspace, a))
      throw std::invalid_argument("Ascend vocabulary cross entropy workspace overlaps a tensor");

    auto *base = static_cast<char *>(ctx.workspace);
    auto reserve = [&](AclTensorCache &desc, std::size_t size) {
      auto *tensor = desc.get(base);
      if (!tensor)
        throw std::runtime_error("Cannot bind Ascend vocabulary cross entropy workspace");
      base += aligned(size);
      return tensor;
    };
    auto *safe = reserve(safe_, rows_ * sizeof(std::int64_t));
    auto *invalid = reserve(invalid_, rows_);
    auto *column = reserve(column_, rows_ * sizeof(float));
    auto *matrix = reserve(matrix_, a.logits.numel() * sizeof(float));
    auto *x = bind(logits_, a.logits);
    auto *labels = bind(labels_, a.targets);
    auto *maxima = bind(maxima_, a.row_max);
    auto *inverse = bind(inverse_, a.inverse_sum);
    Submit q(ctx, {labels_, safe_, zero_, last_});

    // Neither gather nor scatter can receive an unchecked index. No target
    // values leave the device, and even INT64 extremes stay in integer form.
    q.call<aclnnClampGetWorkspaceSize, aclnnClamp>("Clamp", labels, zero_.get(), last_.get(), safe);
    q.call<aclnnNeTensorGetWorkspaceSize, aclnnNeTensor>("NeTensor", labels, safe, invalid);
    if (!fp32_)
      q.call<aclnnCastGetWorkspaceSize, aclnnCast>("Cast logits", x, ACL_FLOAT, matrix);
    if constexpr (!backward)
      q.call<aclnnAmaxGetWorkspaceSize, aclnnAmax>("Amax", fp32_ ? x : matrix, axis_.get(), true, maxima);
    if (fp32_)
      q.call<aclnnSubGetWorkspaceSize, aclnnSub>("Sub", x, maxima, one_.get(), matrix);
    else
      q.call<aclnnInplaceSubGetWorkspaceSize, aclnnInplaceSub>("InplaceSub", matrix, maxima, one_.get());
    if constexpr (!backward)
      q.call<aclnnGatherGetWorkspaceSize, aclnnGather>("Gather", matrix, axis_value_, safe, column);
    q.call<aclnnInplaceExpGetWorkspaceSize, aclnnInplaceExp>("InplaceExp", matrix);

    if constexpr (backward) {
      auto *out = bind(output_, a.grad_logits);
      auto *grad = fp32_ ? out : reserve(gradient_, a.logits.numel() * sizeof(float));
      q.call<aclnnInplaceMulGetWorkspaceSize, aclnnInplaceMul>("Normalize", matrix, inverse);
      q.call<aclnnInplaceFillScalarGetWorkspaceSize, aclnnInplaceFillScalar>("Fill", column, minus_.get());
      q.call<aclnnScatterAddGetWorkspaceSize, aclnnScatterAdd>("ScatterAdd", matrix, axis_value_, safe, column, grad);
      q.call<aclnnInplaceMulGetWorkspaceSize, aclnnInplaceMul>("Weight", grad, bind(loss_, a.grad_loss));
      mask(q, grad, invalid);
      if (!fp32_)
        q.call<aclnnCastGetWorkspaceSize, aclnnCast>("Cast gradient", grad, ascend::ToAclDtype(a.logits.dtype()), out);
    } else {
      auto *loss = bind(loss_, a.loss);
      q.call<aclnnReduceSumGetWorkspaceSize, aclnnReduceSum>("ReduceSum", matrix, axis_.get(), true, ACL_FLOAT, loss);
      q.call<aclnnReciprocalGetWorkspaceSize, aclnnReciprocal>("Reciprocal", loss, inverse);
      q.call<aclnnInplaceLogGetWorkspaceSize, aclnnInplaceLog>("Log", loss);
      q.call<aclnnInplaceSubGetWorkspaceSize, aclnnInplaceSub>("NLL", loss, column, one_.get());
      mask(q, loss, invalid);
    }
  }

private:
  static std::size_t aligned(std::size_t n) { return (n + alignment - 1) / alignment * alignment; }

  static bool disjoint(const Tensor &workspace, const Args &a) {
    using rules::vocab_detail::disjoint;
    if constexpr (backward)
      return bool(disjoint(workspace, {&a.logits, &a.targets, &a.row_max, &a.inverse_sum,
                                       &a.grad_loss, &a.grad_logits}, true));
    else
      return bool(disjoint(workspace, {&a.logits, &a.targets, &a.row_max, &a.inverse_sum, &a.loss}, true));
  }

  void mask(Submit &q, aclTensor *out, aclTensor *invalid) {
    q.call<aclnnInplaceMaskedFillScalarGetWorkspaceSize, aclnnInplaceMaskedFillScalar>(
        "MaskedFill", out, invalid, nan_.get());
  }

  const std::int64_t rows_, width_;
  const bool fp32_;
  std::size_t bytes_;
  AclTensorCache logits_, labels_, safe_, invalid_, maxima_, inverse_, loss_, column_, matrix_, gradient_, output_;
  const std::int64_t axis_value_ = 1;
  std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> axis_{
      aclCreateIntArray(&axis_value_, 1), aclDestroyIntArray};
  Scalar zero_ = scalar(std::int64_t{0}, ACL_INT64), last_;
  Scalar one_ = scalar(1.f, ACL_FLOAT), minus_ = scalar(-1.f, ACL_FLOAT);
  Scalar nan_ = scalar(std::numeric_limits<float>::quiet_NaN(), ACL_FLOAT);
};

template <class Contract> void add(sdk::Registry &registry, const char *name) {
  const auto id = std::string(name) + ':' + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
      [](const Context &ctx, const typename Contract::Args &a, const auto &) {
        if (!active(ctx) || a.logits.size(1) > std::numeric_limits<std::int32_t>::max() ||
            a.logits.numel() > std::numeric_limits<std::int32_t>::max() ||
            !a.logits.IsContiguous() || !a.targets.IsContiguous() ||
            !a.row_max.IsContiguous() || !a.inverse_sum.IsContiguous())
          return Support::No("Ascend vocabulary cross entropy requires contiguous tensors in the INT32 index range, a stream and a workspace allocator");
        if constexpr (std::is_same_v<Contract, Forward>) {
          if (!a.loss.IsContiguous())
            return Support::No("Ascend vocabulary loss requires a contiguous output");
        } else if (!a.grad_loss.IsContiguous() || !a.grad_logits.IsContiguous()) {
          return Support::No("Ascend vocabulary gradient requires a contiguous input and output");
        }
        return Support::Yes();
      }, [](const Context &, const auto &a, const auto &) { return std::make_unique<Plan<Contract>>(a); }, device});
  registry.set_default<Contract>(device, id);
}

struct ascend_aclnn_vocab_cross_entropy final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_vocab_cross_entropy::publish(sdk::Registry &registry) {
  add<Forward>(registry, "ascend.aclnn.vocab_cross_entropy");
  add<Backward>(registry, "ascend.aclnn.vocab_cross_entropy_backward");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_vocab_cross_entropy)
