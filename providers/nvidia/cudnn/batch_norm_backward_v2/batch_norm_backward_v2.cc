#include "../../../common/workspace.h"
#include <infini/ops/contracts/batch_norm_backward.h>

#include "../common/runtime.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace infini::ops::nvidia {
void parameter_gradients(const Context &, const contracts::BatchNormBackward::Args &);
}

namespace {
using namespace infini::ops;
using Contract = contracts::BatchNormBackward;
namespace vendor = infini::ops::nvidia::cudnn;
constexpr auto device = Device::Type::kNvidia;

Support supports(const Context &context, const Contract::Args &args,
                 const Contract::Attrs &attrs) {
  if (!vendor::current_context(context) || !attrs.epsilon ||
      (args.grad_input && *attrs.epsilon < CUDNN_BN_MIN_EPSILON))
    return Support::No("cuDNN BN backward requires an owning stream and explicit vendor-valid epsilon");
  std::size_t elements = 1;
  for (const auto extent : args.input.shape()) {
    if (!extent || extent > INT_MAX / elements)
      return Support::No("cuDNN BN backward exceeds int32 tensor dimensions");
    elements *= extent;
  }
  for (const auto *tensor : {&args.input, &args.grad_out, &args.saved_mean,
                             &args.saved_invstd, args.weight ? &*args.weight : nullptr,
                             args.grad_input ? &*args.grad_input : nullptr,
                             args.grad_weight ? &*args.grad_weight : nullptr,
                             args.grad_bias ? &*args.grad_bias : nullptr}) {
    if (tensor && reinterpret_cast<std::uintptr_t>(tensor->data()) % alignof(float))
      return Support::No("BN backward requires float-aligned storage");
    if (tensor && args.grad_input && !tensor->IsContiguous())
      return Support::No("cuDNN BN backward requires contiguous FP32 NCHW and channel vectors");
  }
  return Support::Yes();
}

class ParameterPlan final : public sdk::Implementation<Contract> {
 public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    nvidia::parameter_gradients(ctx, a);
  }
};

class BackwardPlan final : public sdk::Implementation<Contract> {
 public:
  BackwardPlan(const Context &context, const Contract::Args &args)
      : owner_(vendor::Handle::acquire(vendor::current_context(context), context.device.index())),
        writes_(args.grad_input || args.grad_weight || args.grad_bias) {
    if (!writes_) return;
    vendor::check(cudnnSetTensor4dDescriptor(input_.get(), CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
        args.input.size(0), args.input.size(1), args.input.size(2), args.input.size(3)),
        "set BN backward input descriptor");
    vendor::check(cudnnDeriveBNTensorDescriptor(parameters_.get(), input_.get(), CUDNN_BATCHNORM_SPATIAL),
        "derive BN backward parameter descriptor");
    // The vendor API always writes all three gradients and requires gamma.
    // Missing public outputs are separate scratch destinations, not aliases.
    if (!args.weight) gamma_ = reserve(args.input.size(1));
    if (!args.grad_input) dx_ = reserve(args.input.numel());
    if (!args.grad_weight) dw_ = reserve(args.input.size(1));
    if (!args.grad_bias) db_ = reserve(args.input.size(1));
  }

  std::size_t workspace_size_in_bytes() const override { return workspace_; }
  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (!writes_) return;
    provider_detail::check_workspace(context, workspace_, alignof(float),
        {&args.input, &args.grad_out, &args.saved_mean, &args.saved_invstd,
         args.weight ? &*args.weight : nullptr, args.grad_input ? &*args.grad_input : nullptr,
         args.grad_weight ? &*args.grad_weight : nullptr, args.grad_bias ? &*args.grad_bias : nullptr});
    const auto handle = owner_->get(vendor::current_context(context));
    vendor::check(cudnnSetStream(handle, static_cast<cudaStream_t>(context.stream)),
                  "set BN backward stream");
    const auto scratch = [&](std::size_t offset) {
      return static_cast<std::byte *>(context.workspace) + offset;
    };
    const auto destination = [&](const std::optional<Tensor> &tensor, std::size_t offset) -> void * {
      return tensor ? const_cast<void *>(tensor->data()) : scratch(offset);
    };
    constexpr float one = 1.f, zero = 0.f;
    const void *gamma = args.weight ? args.weight->data() : scratch(gamma_);
    if (!args.weight)
      vendor::check(cudnnSetTensor(handle, parameters_.get(), const_cast<void *>(gamma), &one),
                    "initialize BN backward unit scale");
    vendor::check(cudnnBatchNormalizationBackward(handle, CUDNN_BATCHNORM_SPATIAL,
        &one, &zero, &one, &zero, input_.get(), args.input.data(), input_.get(), args.grad_out.data(),
        input_.get(), destination(args.grad_input, dx_), parameters_.get(), gamma,
        destination(args.grad_weight, dw_), destination(args.grad_bias, db_),
        *attrs.epsilon, args.saved_mean.data(), args.saved_invstd.data()),
        "submit cuDNN BN backward");
    // Plan retirement retains descriptors/handle and workspace through completion,
    // including a failure after the optional unit-scale initialization submission.
  }

 private:
  std::size_t reserve(std::size_t elements) {
    const auto offset = (workspace_ + 255) & ~std::size_t{255};
    workspace_ = offset + elements * sizeof(float);
    return offset;
  }

  std::shared_ptr<vendor::Handle> owner_;
  vendor::TensorDescriptor input_, parameters_;
  bool writes_;
  std::size_t workspace_ = 0, gamma_ = 0, dx_ = 0, dw_ = 0, db_ = 0;
};

struct nvidia_cudnn_batch_norm_backward_v2 final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cudnn_batch_norm_backward_v2::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cudnn.batch_norm_backward.v2";
  registry.add_domain<Contract>({id, Contract::hash, supports,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &)
          -> std::unique_ptr<sdk::Implementation<Contract>> {
        if (!args.grad_input) return std::make_unique<ParameterPlan>();
        return std::make_unique<BackwardPlan>(context, args);
      }, device}, sdk::DomainRole::Standalone);
  // CUDA remains the primary. The parameter-only path can also bind strides.
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cudnn_batch_norm_backward_v2)
