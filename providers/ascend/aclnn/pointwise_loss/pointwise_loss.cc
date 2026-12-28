#include "../../../common/copy/strided_unary.h"
#include <infini/ops/contracts/mse.h>
#include <infini/ops/contracts/copy.h>
#include <infini/ops/contracts/relu.h>
#include <infini/ops/contracts/sum.h>
#include <infini/ops/contracts/threshold_backward.h>
#include <infini/ops/rules/unary_pointwise_v1.h>

#include "../common/launch.h"
#include "aclnnop/aclnn_mse_loss.h"
#include "aclnnop/aclnn_mse_loss_backward.h"
#include "aclnnop/aclnn_reduce_sum.h"
#include "aclnnop/aclnn_relu.h"
#include "aclnnop/aclnn_threshold_backward.h"

#include <algorithm>
#include <memory>
#include <optional>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using ascend::aclnn::bind;
using ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;

template <auto Query, auto Execute, typename... Args>
void submit(ascend::aclnn::EagerWorkspace &eager_, const Context &context, const char *operation, Args... args) {
  std::uint64_t bytes = 0;
  aclOpExecutor *executor = nullptr;
  check(Query(args..., &bytes, &executor), operation);
  if (!executor)
    throw std::runtime_error(std::string(operation) + " returned no executor");
  const auto stream = static_cast<aclrtStream>(context.stream);
  auto *workspace = eager_.get(context, bytes);
  check(Execute(workspace, bytes, executor, stream), operation);
}

bool pointwise_tensor(const Tensor &tensor) {
  const auto dtype = tensor.dtype();
  return (dtype == DataType::kFloat32 || dtype == DataType::kBFloat16) && tensor.IsContiguous();
}

bool on_active_device(const Context &context) {
  int ordinal = -1;
  return context.stream && context.device.type() == device &&
         aclrtGetDevice(&ordinal) == ACL_SUCCESS && ordinal == context.device.index();
}

class ReluPlan final : public sdk::Implementation<contracts::Relu> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  explicit ReluPlan(const contracts::Relu::Args &args) : input_(args.input), out_(args.out) {}

  void execute(const Context &context, const contracts::Relu::Args &args,
               const contracts::Relu::Attrs &) override {
    if (args.out.numel())
      submit<aclnnReluGetWorkspaceSize, aclnnRelu>(eager_, context, "ACLNN ReLU",
                                                 bind(input_, args.input), bind(out_, args.out));
  }

private:
  AclTensorCache input_, out_;
};

class ThresholdPlan final : public sdk::Implementation<contracts::ThresholdBackward> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  explicit ThresholdPlan(const contracts::ThresholdBackward::Args &args)
      : grad_(args.input), input_(args.other), out_(args.out),
        threshold_(aclCreateScalar(&zero_, ACL_DOUBLE), aclDestroyScalar) {
    if (!threshold_)
      throw std::runtime_error("Ascend ThresholdBackward could not allocate its threshold");
  }

  void execute(const Context &context, const contracts::ThresholdBackward::Args &args,
               const contracts::ThresholdBackward::Attrs &) override {
    if (args.out.numel())
      submit<aclnnThresholdBackwardGetWorkspaceSize, aclnnThresholdBackward>(
          eager_, context, "ACLNN ThresholdBackward", bind(grad_, args.input), bind(input_, args.other),
          threshold_.get(), bind(out_, args.out));
  }

private:
  AclTensorCache grad_, input_, out_;
  double zero_ = 0;
  std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> threshold_;
};

class MsePlan final : public sdk::Implementation<contracts::Mse> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  explicit MsePlan(const contracts::Mse::Args &args)
      : input_(args.input), target_(args.target), out_(args.out) {
    if (args.grad)
      grad_.emplace(*args.grad);
  }

  void execute(const Context &context, const contracts::Mse::Args &args,
               const contracts::Mse::Attrs &attrs) override {
    auto *input = bind(input_, args.input);
    auto *target = bind(target_, args.target);
    auto *out = bind(out_, args.out);
    if (args.grad) {
      submit<aclnnMseLossBackwardGetWorkspaceSize, aclnnMseLossBackward>(
          eager_, context, "ACLNN MSELossBackward", bind(*grad_, *args.grad), input, target, attrs.reduction, out);
    } else {
      submit<aclnnMseLossGetWorkspaceSize, aclnnMseLoss>(
          eager_, context, "ACLNN MSELoss", input, target, attrs.reduction, out);
    }
  }

private:
  AclTensorCache input_, target_, out_;
  std::optional<AclTensorCache> grad_;
};

using Sum = contracts::Sum;
using Copy = contracts::Copy;

// Retain the existing direct uniform reduction. Other non-contiguous
// inputs use the prepared Copy child and the caller's stream-ordered scratch.
bool stage_input(const Tensor &input) {
  const bool uniform = input.ndim() == 2 && input.dtype() == DataType::kFloat32 &&
                       input.stride(0) == 0 && input.stride(1) == 0;
  return !uniform && !input.IsContiguous();
}

Tensor sum_view(const Tensor &input, void *data = nullptr) {
  return stage_input(input) ? Tensor(data, input.shape(), input.dtype(), input.device()) : input;
}

class SumPlan final : public sdk::Implementation<contracts::Sum> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  SumPlan(const sdk::Registry &local, const Context &context,
          const Sum::Args &args, const Sum::Attrs &attrs)
      : input_(sum_view(args.input)), out_(args.out),
        axis_value_((*attrs.dim)[0] < 0 ? (*attrs.dim)[0] + args.input.ndim() : (*attrs.dim)[0]),
        axis_(aclCreateIntArray(&axis_value_, 1), aclDestroyIntArray), keepdim_(attrs.keepdim) {
    if (!axis_)
      throw std::runtime_error("Ascend ReduceSum could not allocate its axis descriptor");
    if (stage_input(args.input)) {
      bytes_ = args.input.numel() * args.input.element_size();
      copy_.emplace(local.prepare<Copy>(context, {args.input, sum_view(args.input)}, {}));
    }
  }

  std::size_t workspace_size_in_bytes() const override { return bytes_; }

  void execute(const Context &context, const Sum::Args &args, const Sum::Attrs &) override {
    const auto input = sum_view(args.input, context.workspace);
    if (copy_) {
      if (reinterpret_cast<std::uintptr_t>(context.workspace) % 256 ||
          !rules::unary_detail::validate_storage(args.input, input, true, rules::unary_detail::Aliasing::Disjoint) ||
          !rules::unary_detail::validate_storage(args.out, input, true, rules::unary_detail::Aliasing::Disjoint))
        throw std::invalid_argument("Ascend Sum requires aligned, disjoint workspace");
      auto child = context;
      child.workspace = nullptr;
      child.workspace_size_in_bytes = 0;
      copy_->run(child, {args.input, input});
    }
    submit<aclnnReduceSumGetWorkspaceSize, aclnnReduceSum>(
        eager_, context, "ACLNN ReduceSum", bind(input_, input), axis_.get(), keepdim_,
        args.out.dtype() == DataType::kFloat32 ? ACL_FLOAT : ACL_BF16, bind(out_, args.out));
  }

private:
  std::size_t bytes_ = 0;
  std::optional<sdk::Plan<Copy>> copy_;
  AclTensorCache input_, out_;
  std::int64_t axis_value_;
  std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> axis_;
  bool keepdim_;
};

template <class Contract, class Eligible, class Prepare>
void add(sdk::Registry &registry, const char *name, Eligible eligible, Prepare prepare) {
  const auto id = std::string(name) + ':' + Contract::hash;
  registry.add<Contract>({id, Contract::hash, eligible, prepare, device});
  registry.set_default<Contract>(device, id);
}

struct ascend_aclnn_pointwise_loss final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_pointwise_loss::publish(sdk::Registry &registry) {
  movement::register_strided<contracts::Relu, ReluPlan>(registry, device, "ascend.aclnn.views.");
  add<contracts::Relu>(registry, "ascend.aclnn.relu",
      [](const Context &ctx, const auto &a, const auto &) {
        if (!on_active_device(ctx) || !pointwise_tensor(a.input) || !pointwise_tensor(a.out))
          return Support::No("Ascend ReLU requires contiguous FP32 or BF16 on the owning device stream");
        return rules::unary_detail::validate_storage(a.input, a.out, false,
                                                    rules::unary_detail::Aliasing::Disjoint);
      }, [](const Context &, const auto &a, const auto &) { return std::make_unique<ReluPlan>(a); });

  add<contracts::ThresholdBackward>(registry, "ascend.aclnn.threshold_backward",
      [](const Context &ctx, const auto &a, const auto &attrs) {
        return on_active_device(ctx) && attrs.threshold == 0 && pointwise_tensor(a.input) &&
                       pointwise_tensor(a.other) && pointwise_tensor(a.out)
            ? Support::Yes() : Support::No("Ascend ThresholdBackward requires contiguous FP32 or BF16 and threshold=0");
      }, [](const Context &, const auto &a, const auto &) { return std::make_unique<ThresholdPlan>(a); });

  add<contracts::Mse>(registry, "ascend.aclnn.mse",
      [](const Context &ctx, const auto &a, const auto &attrs) {
        return on_active_device(ctx) && (attrs.reduction == 1 || attrs.reduction == 2) && a.input.numel() && pointwise_tensor(a.input) &&
                       pointwise_tensor(a.target) && pointwise_tensor(a.out) &&
                       (!a.grad || pointwise_tensor(*a.grad))
            ? Support::Yes() : Support::No("Ascend MSE requires nonempty contiguous FP32 or BF16 and mean or sum reduction");
      }, [](const Context &, const auto &a, const auto &) { return std::make_unique<MsePlan>(a); });

  const auto id = std::string("ascend.aclnn.sum:") + Sum::hash;
  registry.add_composed<Sum>(id, device,
      [](const Context &ctx, const Sum::Args &a, const Sum::Attrs &attrs) {
        if (!on_active_device(ctx) || !a.input.numel() || !pointwise_tensor(a.out) ||
            !attrs.dim || attrs.dim->size() != 1)
          return Support::No("Ascend Sum requires one axis and a contiguous result on the owning device");
        const auto axis = attrs.dim->front();
        const auto rank = static_cast<std::int64_t>(a.input.ndim());
        if (rank < 1 || rank > 8 || axis < -rank || axis >= rank ||
            (a.input.dtype() != DataType::kFloat32 && a.input.dtype() != DataType::kBFloat16))
          return Support::No("Ascend Sum requires a valid axis and rank 1-8 FP32 or BF16 input");
        if (stage_input(a.input) &&
            a.input.numel() > rules::unary_detail::max_span / a.input.element_size())
          return Support::No("Ascend Sum workspace exceeds addressable range");
        return Support::Yes();
      },
      [](const sdk::Registry &local, const Context &ctx, const Sum::Args &a, const Sum::Attrs &) {
        return stage_input(a.input)
            ? local.can_prepare<Copy>(ctx, {a.input, sum_view(a.input)}, {}) : Support::Yes();
      },
      [](const sdk::Registry &local, const Context &ctx, const Sum::Args &a, const Sum::Attrs &attrs) {
        return std::make_unique<SumPlan>(local, ctx, a, attrs);
      });
  registry.set_default<Sum>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_pointwise_loss)
