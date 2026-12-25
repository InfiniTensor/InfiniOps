#include <infini/ops/contracts/batch_norm_training.h>
#include "../common/runtime.h"

#include <climits>
#include <cmath>

namespace {
using namespace infini::ops;
namespace vendor = infini::ops::nvidia::cudnn;
constexpr auto device = Device::Type::kNvidia;
using Contract = contracts::BatchNormTraining;

bool contiguous_f32(const Tensor &tensor) {
  return tensor.dtype() == DataType::kFloat32 && tensor.IsContiguous();
}

Support supports(const Context &context, const Contract::Args &args,
                 const Contract::Attrs &attrs) {
  if (!vendor::current_context(context) || args.input.ndim() != 4 ||
      !contiguous_f32(args.input) ||
      !args.weight || !contiguous_f32(*args.weight))
    return Support::No("cuDNN training BatchNorm requires affine contiguous FP32 NCHW and an owning stream");
  std::size_t elements = 1;
  for (const auto dimension : args.input.shape()) {
    if (!dimension || dimension > INT_MAX / elements)
      return Support::No("cuDNN training BatchNorm dimensions exceed int32");
    elements *= dimension;
  }
  if (!args.bias || !contiguous_f32(*args.bias) || !contiguous_f32(args.out) ||
      !contiguous_f32(args.running_mean) || !contiguous_f32(args.running_variance) ||
      !contiguous_f32(args.saved_mean) || !contiguous_f32(args.saved_invstd) ||
      !std::isfinite(attrs.epsilon) || attrs.epsilon < CUDNN_BN_MIN_EPSILON)
    return Support::No("cuDNN BatchNormTraining requires contiguous affine/statistic tensors and vendor-valid epsilon");
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
 public:
  Plan(const Context &context, const typename Contract::Args &args)
      : owner_(vendor::Handle::acquire(vendor::current_context(context), context.device.index())) {
    vendor::check(cudnnSetTensor4dDescriptor(input_.get(), CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                    args.input.size(0), args.input.size(1), args.input.size(2), args.input.size(3)),
                  "set BatchNorm input descriptor");
    vendor::check(cudnnDeriveBNTensorDescriptor(parameters_.get(), input_.get(), CUDNN_BATCHNORM_SPATIAL),
                  "derive BatchNorm parameter descriptor");
  }

  bool capture_safe() const override { return false; }

  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    const auto handle = owner_->get(vendor::current_context(context));
    vendor::check(cudnnSetStream(handle, static_cast<cudaStream_t>(context.stream)), "set BatchNorm stream");
    constexpr float one = 1, zero = 0;
    vendor::check(cudnnBatchNormalizationForwardTraining(handle, CUDNN_BATCHNORM_SPATIAL,
          &one, &zero, input_.get(), args.input.data(), input_.get(), const_cast<void *>(args.out.data()),
          parameters_.get(), args.weight->data(), args.bias->data(), attrs.momentum,
          const_cast<void *>(args.running_mean.data()), const_cast<void *>(args.running_variance.data()),
          attrs.epsilon, const_cast<void *>(args.saved_mean.data()),
          const_cast<void *>(args.saved_invstd.data())), "submit BatchNorm training");
    // No host synchronization. The existing Plan owner/retirement protocol
    // retains these descriptors and the handle until stream completion.
  }

 private:
  std::shared_ptr<vendor::Handle> owner_;
  vendor::TensorDescriptor input_, parameters_;
};

struct nvidia_cudnn_batch_norm_training final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cudnn_batch_norm_training::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cudnn.batch_norm_training";
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &context, const typename Contract::Args &args, const typename Contract::Attrs &) {
        return std::make_unique<Plan>(context, args);
      }, device});
  registry.set_default<Contract>(device, id);
}

} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cudnn_batch_norm_training)
