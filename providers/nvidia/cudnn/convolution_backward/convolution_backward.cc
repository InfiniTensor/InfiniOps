#include "../../../common/deterministic_convolution_backward/groups.h"
#include <infini/ops/contracts/convolution_backward.h>
#include "../common/runtime.h"
#ifdef INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND
#include "backend.h"
#endif

#include <algorithm>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::ConvolutionBackward;
namespace vendor = infini::ops::nvidia::cudnn;
constexpr auto device = Device::Type::kNvidia;
constexpr auto limit = std::numeric_limits<int>::max();
using FilterDescriptor = vendor::Descriptor<cudnnFilterDescriptor_t, cudnnCreateFilterDescriptor,
                                            cudnnDestroyFilterDescriptor>;
using ConvDescriptor = vendor::Descriptor<cudnnConvolutionDescriptor_t, cudnnCreateConvolutionDescriptor,
                                          cudnnDestroyConvolutionDescriptor>;

bool valid_tensor(const Tensor &tensor) {
  if (tensor.ndim() != 4 || tensor.dtype() != DataType::kFloat32 || !tensor.IsContiguous())
    return false;
  std::size_t elements = 1;
  for (const auto dimension : tensor.shape()) {
    if (!dimension || dimension > limit / elements) return false;
    elements *= dimension;
  }
  return true;
}

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  if (!convolution_detail::supported_groups(args, attrs) || !valid_tensor(args.input) || !valid_tensor(args.weight) ||
      !valid_tensor(args.grad_out))
    return Support::No("cuDNN convolution backward requires contiguous FP32 NCHW and dense or depthwise groups");
  for (const auto *tensor : {args.grad_input ? &*args.grad_input : nullptr,
                            args.grad_weight ? &*args.grad_weight : nullptr,
                            args.grad_bias ? &*args.grad_bias : nullptr})
    if (tensor && !tensor->IsContiguous())
      return Support::No("cuDNN convolution backward requires contiguous output gradients");
#ifdef INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND
  const auto workspace = reinterpret_cast<std::uintptr_t>(context.workspace);
  if (workspace % 32)
    return Support::No("cuDNN convolution backend requires a 32-byte aligned workspace");
  for (const auto *tensor : {&args.input, &args.weight, &args.grad_out,
                            args.grad_input ? &*args.grad_input : nullptr,
                            args.grad_weight ? &*args.grad_weight : nullptr,
                            args.grad_bias ? &*args.grad_bias : nullptr})
    if (tensor) {
      const auto address = reinterpret_cast<std::uintptr_t>(tensor->data());
      if (address % alignof(float))
        return Support::No("cuDNN convolution backend requires float-aligned bindings");
      const auto bytes = tensor->numel()*sizeof(float);
      if (workspace && address && context.workspace_size_in_bytes &&
          (workspace <= address ? address-workspace < context.workspace_size_in_bytes
                                : workspace-address < bytes))
        return Support::No("cuDNN convolution workspace must be disjoint from tensor storage");
    }
#endif
  for (std::size_t axis = 0; axis < 2; ++axis) {
    const auto pad = attrs.padding[axis], stride = attrs.stride[axis], dilation = attrs.dilation[axis];
    if (pad > limit || stride > limit || dilation > limit ||
        static_cast<std::int64_t>(args.input.size(axis + 2)) + 2 * pad > limit ||
        (static_cast<std::int64_t>(args.weight.size(axis + 2)) - 1) * dilation >= limit)
      return Support::No("cuDNN convolution backward geometry exceeds int32");
  }
  // ALGO_1's data/filter paths are deterministic for this NCHW support domain.
  // Do not extend that promise to an unqualified vendor bias reduction.
  if (attrs.deterministic && args.grad_bias)
    return Support::No("deterministic cuDNN convolution bias gradient is not qualified");
  if (!vendor::current_context(context))
    return Support::No("cuDNN convolution backward requires an explicit stream in the active context");
  return Support::Yes();
}

void set_tensor(const vendor::TensorDescriptor &descriptor, const Tensor &tensor) {
  vendor::check(cudnnSetTensor4dDescriptor(descriptor.get(), CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
      tensor.size(0), tensor.size(1), tensor.size(2), tensor.size(3)), "set convolution gradient descriptor");
}

class Plan final : public sdk::Implementation<Contract> {
 public:
  Plan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : owner_(vendor::Handle::acquire(vendor::current_context(context), context.device.index())) {
    set_tensor(input_, args.input);
    set_tensor(gradient_, args.grad_out);
    vendor::check(cudnnSetFilter4dDescriptor(weight_.get(), CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW,
        args.weight.size(0), args.weight.size(1), args.weight.size(2), args.weight.size(3)),
        "set convolution weight gradient descriptor");
    vendor::check(cudnnSetConvolution2dDescriptor(convolution_.get(), attrs.padding[0], attrs.padding[1],
        attrs.stride[0], attrs.stride[1], attrs.dilation[0], attrs.dilation[1],
        CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT), "set backward convolution descriptor");
    if (attrs.groups > 1)
      vendor::check(cudnnSetConvolutionGroupCount(convolution_.get(), static_cast<int>(attrs.groups)),
                    "set backward convolution groups");
    vendor::check(cudnnSetConvolutionMathType(convolution_.get(), CUDNN_FMA_MATH), "set backward FP32 math");
    if (args.grad_bias)
      vendor::check(cudnnSetTensor4dDescriptor(bias_.get(), CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
          1, args.weight.size(0), 1, 1), "set bias gradient descriptor");
    const auto handle = owner_->get(vendor::current_context(context));
    std::size_t bytes = 0;
    if (args.grad_input) {
#ifdef INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND
      data_ = std::make_unique<vendor::BackwardGraph>(context, handle, *args.grad_input,
          args.grad_out, args.weight, attrs, true);
      bytes = data_->workspace_size();
#else
      vendor::check(cudnnGetConvolutionBackwardDataWorkspaceSize(handle, weight_.get(), gradient_.get(),
          convolution_.get(), input_.get(), CUDNN_CONVOLUTION_BWD_DATA_ALGO_1, &bytes),
          "query backward data workspace");
#endif
      workspace_ = bytes;
    }
    if (args.grad_weight) {
#ifdef INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND
      filter_ = std::make_unique<vendor::BackwardGraph>(context, handle, args.input,
          args.grad_out, *args.grad_weight, attrs, false);
      bytes = filter_->workspace_size();
#else
      vendor::check(cudnnGetConvolutionBackwardFilterWorkspaceSize(handle, input_.get(), gradient_.get(),
          convolution_.get(), weight_.get(), CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1, &bytes),
          "query backward filter workspace");
#endif
      workspace_ = std::max(workspace_, bytes);
    }
#ifdef INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND
    staging_ = vendor::AlignedBackwardBindings::reserve(args, workspace_);
#endif
  }

  std::size_t workspace_size_in_bytes() const override { return workspace_; }
  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    const auto handle = owner_->get(vendor::current_context(context));
#ifdef INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND
    using Bindings = vendor::AlignedBackwardBindings;
    const Bindings bound(context,args,staging_);
    // Check every output binding before submitting even the first operation.
    if (data_) data_->validate(context, bound[Bindings::GradInput], bound[Bindings::GradOut], bound[Bindings::Weight]);
    if (filter_) filter_->validate(context, bound[Bindings::Input], bound[Bindings::GradOut], bound[Bindings::GradWeight]);
    // Both binding packs must be ready before either gradient is submitted.
    const auto data_binding = data_ ? data_->bind(context, bound[Bindings::GradInput], bound[Bindings::GradOut], bound[Bindings::Weight]) : nullptr;
    const auto filter_binding = filter_ ? filter_->bind(context, bound[Bindings::Input], bound[Bindings::GradOut], bound[Bindings::GradWeight]) : nullptr;
#endif
    vendor::check(cudnnSetStream(handle, static_cast<cudaStream_t>(context.stream)), "set backward convolution stream");
#ifdef INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND
    bound.copy_inputs(context);
#endif
    constexpr float one = 1, zero = 0;
    if (args.grad_input) {
#ifdef INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND
      data_->submit(handle, *data_binding);
#else
      vendor::check(cudnnConvolutionBackwardData(handle, &one, weight_.get(), args.weight.data(),
          gradient_.get(), args.grad_out.data(), convolution_.get(), CUDNN_CONVOLUTION_BWD_DATA_ALGO_1,
          context.workspace, workspace_, &zero, input_.get(), const_cast<void *>(args.grad_input->data())),
          "submit convolution data gradient");
#endif
    }
    if (args.grad_weight) {
#ifdef INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND
      filter_->submit(handle, *filter_binding);
#else
      vendor::check(cudnnConvolutionBackwardFilter(handle, &one, input_.get(), args.input.data(),
          gradient_.get(), args.grad_out.data(), convolution_.get(), CUDNN_CONVOLUTION_BWD_FILTER_ALGO_1,
          context.workspace, workspace_, &zero, weight_.get(), const_cast<void *>(args.grad_weight->data())),
          "submit convolution weight gradient");
#endif
    }
    if (args.grad_bias) {
#ifdef INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND
      const auto *dy = bound[Bindings::GradOut].data();
      auto *db = const_cast<void *>(bound[Bindings::GradBias].data());
#else
      const auto *dy = args.grad_out.data();
      auto *db = const_cast<void *>(args.grad_bias->data());
#endif
      vendor::check(cudnnConvolutionBackwardBias(handle, &one, gradient_.get(), dy,
          &zero, bias_.get(), db), "submit convolution bias gradient");
    }
#ifdef INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND
    bound.copy_outputs(context);
#endif
  }

 private:
  std::shared_ptr<vendor::Handle> owner_;
  vendor::TensorDescriptor input_, gradient_, bias_;
  FilterDescriptor weight_;
  ConvDescriptor convolution_;
#ifdef INFINIOPS_NVIDIA_CUDNN_CONVOLUTION_BACKEND
  std::unique_ptr<vendor::BackwardGraph> data_, filter_;
  vendor::AlignedBackwardBindings::Offsets staging_{};
#endif
  std::size_t workspace_ = 0;
};

struct nvidia_cudnn_convolution_backward final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cudnn_convolution_backward::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cudnn.convolution_backward";
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<Plan>(context, args, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cudnn_convolution_backward)
