#include <infini/ops/contracts/batch_norm_inference.h>
#include <infini/ops/contracts/batch_norm_backward.h>
#include <infini/ops/contracts/batch_norm_training.h>
#include <infini/ops/contracts/convolution.h>
#include <infini/ops/contracts/convolution_backward.h>
#include <infini/ops/contracts/avg_pool2d.h>
#include <infini/ops/contracts/max_pool2d.h>
#include <infini/ops/contracts/max_pool2d_backward.h>

#include "../common/launch.h"
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_batch_norm.h>
#include <aclnnop/aclnn_batch_norm_backward_reduce.h>
#include <aclnnop/aclnn_batch_norm_elemt_backward.h>
#include <aclnnop/aclnn_convolution.h>
#include <aclnnop/aclnn_convolution_backward.h>
#include <aclnnop/aclnn_avgpool2d.h>
#include <aclnnop/aclnn_max_pool2d_with_indices.h>
#include <aclnnop/aclnn_max_pool2d_with_indices_backward.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_rsqrt.h>
#include <aclnnop/aclnn_fill_scalar.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using ascend::aclnn::bind;
using ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;

template <auto Query, auto Execute, class... Args>
void submit(const Context &context, const char *name, Args... args) {
  std::uint64_t bytes = 0;
  aclOpExecutor *executor = nullptr;
  check(Query(args..., &bytes, &executor), name);
  if (!executor)
    throw std::runtime_error(std::string(name) + " returned no executor");
  const auto stream = static_cast<aclrtStream>(context.stream);
  auto &workspace = GetWorkspacePool().Ensure(stream, bytes);
  check(Execute(workspace.buf, bytes, executor, stream), name);
}

bool active_stream(const Context &context) {
  int ordinal = -1;
  return context.stream && context.device.type() == device &&
         aclrtGetDevice(&ordinal) == ACL_SUCCESS && ordinal == context.device.index();
}

Support deterministic_context() {
#ifdef INFINIRT_WITH_CONTEXT_DETERMINISM
  bool enabled = false;
  const auto status = infini::rt::runtime::GetContextDeterministic(&enabled);
  if (status != infini::rt::runtime::kSuccess)
    return Support::No("InfiniRT could not verify deterministic Ascend context");
  if (enabled) return Support::Yes();
  return Support::No("start a fresh InfiniRT process with INFINI_RT_DETERMINISTIC=1");
#else
  return Support::No("the installed InfiniRT lacks deterministic context support");
#endif
}

bool nchw(const Tensor &tensor) {
  return tensor.ndim() == 4 && tensor.IsContiguous() && tensor.numel() != 0;
}

class NchwTensor {
public:
  explicit NchwTensor(const Tensor &tensor) : NchwTensor(tensor, tensor.dtype()) {}

  NchwTensor(const Tensor &tensor, DataType dtype) : dtype_(ToAclDtype(dtype)) {
    for (std::size_t i = 0; i < shape_.size(); ++i) {
      shape_[i] = tensor.size(i);
      strides_[i] = tensor.stride(i);
    }
  }

  aclTensor *get(const Tensor &tensor) {
    return get(const_cast<void *>(tensor.data()));
  }

  aclTensor *get(void *data) {
    if (!descriptor_) {
      descriptor_.reset(aclCreateTensor(shape_.data(), shape_.size(), dtype_, strides_.data(),
                                        0, ACL_FORMAT_NCHW, shape_.data(), shape_.size(), data));
      if (!descriptor_)
        throw std::runtime_error("Ascend vision provider could not create an NCHW view");
    } else {
      check(aclSetRawTensorAddr(descriptor_.get(), data), "rebind ACL tensor");
    }
    return descriptor_.get();
  }

private:
  struct Destroy {
    void operator()(aclTensor *tensor) const {
      if (IsAclRuntimeAlive()) aclDestroyTensor(tensor);
    }
  };
  std::array<std::int64_t, 4> shape_{}, strides_{};
  aclDataType dtype_;
  std::unique_ptr<aclTensor, Destroy> descriptor_;
};

using IntArray = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;
IntArray int_array(const std::vector<std::int64_t> &values) {
  IntArray descriptor(aclCreateIntArray(values.data(), values.size()), aclDestroyIntArray);
  if (!descriptor)
    throw std::runtime_error("Ascend vision provider could not create an integer descriptor");
  return descriptor;
}

class ConvolutionPlan final : public sdk::Implementation<contracts::Convolution> {
public:
  ConvolutionPlan(const contracts::Convolution::Args &a, const contracts::Convolution::Attrs &attrs)
      : input_(a.input), weight_(a.weight), out_(a.out), stride_(int_array(attrs.stride)),
        padding_(int_array(attrs.padding)), dilation_(int_array(attrs.dilation)),
        output_padding_(int_array({0, 0})) {
    if (a.bias) bias_.emplace(*a.bias);
  }

  void execute(const Context &context, const contracts::Convolution::Args &a,
               const contracts::Convolution::Attrs &attrs) override {
    constexpr std::int8_t keep_dtype = 0;
    submit<aclnnConvolutionGetWorkspaceSize, aclnnConvolution>(context, "ACLNN Convolution",
        input_.get(a.input), weight_.get(a.weight), a.bias ? bind(*bias_, *a.bias) : nullptr,
        stride_.get(), padding_.get(), dilation_.get(), false, output_padding_.get(), attrs.groups,
        out_.get(a.out), keep_dtype);
  }

private:
  NchwTensor input_, weight_, out_;
  std::optional<AclTensorCache> bias_;
  IntArray stride_, padding_, dilation_, output_padding_;
};

class ConvolutionBackwardPlan final : public sdk::Implementation<contracts::ConvolutionBackward> {
public:
  ConvolutionBackwardPlan(const contracts::ConvolutionBackward::Args &a,
                          const contracts::ConvolutionBackward::Attrs &attrs)
      : grad_out_(a.grad_out), input_(a.input), weight_(a.weight),
        stride_(int_array(attrs.stride)), padding_(int_array(attrs.padding)),
        dilation_(int_array(attrs.dilation)), output_padding_(int_array({0, 0})),
        bias_sizes_(int_array({static_cast<std::int64_t>(a.weight.size(0))})),
        requested_{bool(a.grad_input), bool(a.grad_weight), bool(a.grad_bias)},
        mask_(aclCreateBoolArray(requested_.data(), requested_.size()), aclDestroyBoolArray) {
    if (a.grad_input) grad_input_.emplace(*a.grad_input);
    if (a.grad_weight) grad_weight_.emplace(*a.grad_weight);
    if (a.grad_bias) grad_bias_.emplace(*a.grad_bias);
    if (!mask_) throw std::runtime_error("Ascend convolution backward could not create its output mask");
  }

  void execute(const Context &context, const contracts::ConvolutionBackward::Args &a,
               const contracts::ConvolutionBackward::Attrs &attrs) override {
    if (!a.grad_input && !a.grad_weight && !a.grad_bias) return;
    if (attrs.deterministic) {
      const auto support = deterministic_context();
      if (!support) throw std::runtime_error(support.reason);
    }
    constexpr std::int8_t keep_dtype = 0;
    submit<aclnnConvolutionBackwardGetWorkspaceSize, aclnnConvolutionBackward>(
        context, "ACLNN Convolution backward", grad_out_.get(a.grad_out), input_.get(a.input),
        weight_.get(a.weight), a.grad_bias ? bias_sizes_.get() : nullptr,
        stride_.get(), padding_.get(), dilation_.get(), false, output_padding_.get(),
        static_cast<int>(attrs.groups), mask_.get(), keep_dtype,
        a.grad_input ? grad_input_->get(*a.grad_input) : nullptr,
        a.grad_weight ? grad_weight_->get(*a.grad_weight) : nullptr,
        a.grad_bias ? bind(*grad_bias_, *a.grad_bias) : nullptr);
  }

private:
  NchwTensor grad_out_, input_, weight_;
  std::optional<NchwTensor> grad_input_, grad_weight_;
  std::optional<AclTensorCache> grad_bias_;
  IntArray stride_, padding_, dilation_, output_padding_, bias_sizes_;
  std::array<bool, 3> requested_;
  std::unique_ptr<aclBoolArray, decltype(&aclDestroyBoolArray)> mask_;
};

class BatchNormPlan final : public sdk::Implementation<contracts::BatchNormInference> {
public:
  explicit BatchNormPlan(const contracts::BatchNormInference::Args &a)
      : input_(a.input), out_(a.out), mean_(a.mean), variance_(a.variance) {
    if (a.scale) scale_.emplace(*a.scale);
    if (a.bias) bias_.emplace(*a.bias);
  }

  void execute(const Context &context, const contracts::BatchNormInference::Args &a,
               const contracts::BatchNormInference::Attrs &attrs) override {
    submit<aclnnBatchNormGetWorkspaceSize, aclnnBatchNorm>(context, "ACLNN BatchNorm inference",
        input_.get(a.input), a.scale ? bind(*scale_, *a.scale) : nullptr,
        a.bias ? bind(*bias_, *a.bias) : nullptr, bind(mean_, a.mean), bind(variance_, a.variance),
        false, 0.0, attrs.epsilon, out_.get(a.out), nullptr, nullptr);
  }

private:
  NchwTensor input_, out_;
  AclTensorCache mean_, variance_;
  std::optional<AclTensorCache> scale_, bias_;
};

class PreparedAclOp {
public:
  template <class Query, class... Args>
  PreparedAclOp(const char *name, Query query, Args... args) : name_(name) {
    aclOpExecutor *executor = nullptr;
    const auto result = query(args..., &bytes_, &executor);
    executor_.reset(executor);
    check(result, name_);
    if (!executor_)
      throw std::runtime_error(std::string(name_) + " returned no executor");
  }

  std::uint64_t bytes() const { return bytes_; }

  template <class Execute>
  void launch(Execute execute, void *workspace, aclrtStream stream) {
    check(execute(workspace, bytes_, executor_.release(), stream), name_);
  }

private:
  const char *name_;
  std::uint64_t bytes_ = 0;
  std::unique_ptr<aclOpExecutor, decltype(&aclDestroyAclOpExecutor)> executor_{nullptr, aclDestroyAclOpExecutor};
};

class BatchNormTrainingPlan final : public sdk::Implementation<contracts::BatchNormTraining> {
public:
  BatchNormTrainingPlan(const contracts::BatchNormTraining::Args &a,
                        const contracts::BatchNormTraining::Attrs &attrs)
      : input_(a.input), out_(a.out), running_mean_(a.running_mean), running_variance_(a.running_variance),
        saved_mean_(a.saved_mean), saved_invstd_(a.saved_invstd), epsilon_(static_cast<float>(attrs.epsilon)),
        epsilon_scalar_(aclCreateScalar(&epsilon_, ACL_FLOAT), aclDestroyScalar),
        one_scalar_(aclCreateScalar(&one_, ACL_FLOAT), aclDestroyScalar) {
    if (a.weight) weight_.emplace(*a.weight);
    if (a.bias) bias_.emplace(*a.bias);
    if (!epsilon_scalar_ || !one_scalar_)
      throw std::runtime_error("Ascend BatchNorm could not allocate conversion scalars");
  }

  void execute(const Context &context, const contracts::BatchNormTraining::Args &a,
               const contracts::BatchNormTraining::Attrs &attrs) override {
    auto *statistic = bind(saved_invstd_, a.saved_invstd);
    PreparedAclOp normalize("ACLNN BatchNorm training", aclnnBatchNormGetWorkspaceSize,
        input_.get(a.input), a.weight ? bind(*weight_, *a.weight) : nullptr,
        a.bias ? bind(*bias_, *a.bias) : nullptr, bind(running_mean_, a.running_mean),
        bind(running_variance_, a.running_variance), true, attrs.momentum, attrs.epsilon,
        out_.get(a.out), bind(saved_mean_, a.saved_mean), statistic);
    // CANN 8.2's saved slot contains population variance. Convert in place on
    // the stream so the public saved tensor follows the invstd contract.
    PreparedAclOp add_epsilon("ACLNN BatchNorm variance plus epsilon", aclnnInplaceAddsGetWorkspaceSize,
                              statistic, epsilon_scalar_.get(), one_scalar_.get());
    PreparedAclOp inverse_std("ACLNN BatchNorm inverse standard deviation", aclnnInplaceRsqrtGetWorkspaceSize,
                              statistic);
    const auto stream = static_cast<aclrtStream>(context.stream);
    auto &workspace = GetWorkspacePool().Ensure(stream, std::max({normalize.bytes(), add_epsilon.bytes(), inverse_std.bytes()}));
    normalize.launch(aclnnBatchNorm, workspace.buf, stream);
    add_epsilon.launch(aclnnInplaceAdds, workspace.buf, stream);
    inverse_std.launch(aclnnInplaceRsqrt, workspace.buf, stream);
  }

private:
  NchwTensor input_, out_;
  AclTensorCache running_mean_, running_variance_, saved_mean_, saved_invstd_;
  std::optional<AclTensorCache> weight_, bias_;
  float epsilon_, one_ = 1.0f;
  std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> epsilon_scalar_, one_scalar_;
};

class BatchNormBackwardPlan final : public sdk::Implementation<contracts::BatchNormBackward> {
public:
  explicit BatchNormBackwardPlan(const contracts::BatchNormBackward::Args &a)
      : grad_out_(a.grad_out), input_(a.input), mean_(a.saved_mean), invstd_(a.saved_invstd),
        channels_(a.input.size(1)), vector_bytes_((channels_ * sizeof(float) + 31) & ~std::size_t{31}),
        sum_dy_({static_cast<std::int64_t>(channels_)}, ACL_FLOAT, nullptr),
        sum_dy_xmu_({static_cast<std::int64_t>(channels_)}, ACL_FLOAT, nullptr),
        grad_weight_({static_cast<std::int64_t>(channels_)}, ACL_FLOAT, nullptr),
        grad_bias_({static_cast<std::int64_t>(channels_)}, ACL_FLOAT, nullptr),
        counter_({1}, ACL_INT32, nullptr), samples_(static_cast<std::int32_t>(a.input.numel() / channels_)),
        count_(a.grad_input ? aclCreateScalar(&samples_, ACL_INT32) : nullptr, aclDestroyScalar) {
    if (a.weight) weight_.emplace(*a.weight);
    if (a.grad_input) {
      grad_input_.emplace(*a.grad_input);
      if (!count_) throw std::runtime_error("Ascend BatchNorm backward could not allocate count scalar");
    }
  }

  void execute(const Context &context, const contracts::BatchNormBackward::Args &a,
               const contracts::BatchNormBackward::Attrs &) override {
    if (!a.grad_input && !a.grad_weight && !a.grad_bias) return;
    const auto bytes = 4 * vector_bytes_ + sizeof(std::int32_t);
    const auto scratch = context.acquire_workspace(bytes);
    auto *buffer = static_cast<char *>(scratch.data.get());
    if (!buffer || scratch.size_in_bytes < bytes || reinterpret_cast<std::uintptr_t>(buffer) % 32)
      throw std::runtime_error("Ascend BatchNorm backward requires aligned device scratch");
    auto *dy = grad_out_.get(a.grad_out);
    auto *input = input_.get(a.input);
    auto *mean = bind(mean_, a.saved_mean);
    auto *invstd = bind(invstd_, a.saved_invstd);
    auto *weight = a.weight ? bind(*weight_, *a.weight) : nullptr;
    auto *sum_dy = sum_dy_.get(buffer);
    auto *sum_dy_xmu = sum_dy_xmu_.get(buffer + vector_bytes_);
    auto *grad_weight = grad_weight_.get(a.grad_weight ? const_cast<void *>(a.grad_weight->data())
                                                     : buffer + 2 * vector_bytes_);
    auto *grad_bias = grad_bias_.get(a.grad_bias ? const_cast<void *>(a.grad_bias->data())
                                               : buffer + 3 * vector_bytes_);
    if (!sum_dy || !sum_dy_xmu || !grad_weight || !grad_bias)
      throw std::runtime_error("Ascend BatchNorm backward could not bind reduced outputs");

    // On CANN 8.2 the input-gradient path needs both reductions even when
    // the caller requests neither parameter gradient.
    PreparedAclOp reduce("ACLNN BatchNorm gradient reduction", aclnnBatchNormReduceBackwardGetWorkspaceSize,
        dy, input, mean, invstd, weight, bool(a.grad_input), true, true,
        sum_dy, sum_dy_xmu, grad_weight, grad_bias);
    const auto stream = static_cast<aclrtStream>(context.stream);
    if (!a.grad_input) {
      auto &workspace = GetWorkspacePool().Ensure(stream, reduce.bytes());
      reduce.launch(aclnnBatchNormReduceBackward, workspace.buf, stream);
      return;
    }
    auto *counter = counter_.get(buffer + 4 * vector_bytes_);
    if (!counter) throw std::runtime_error("Ascend BatchNorm backward could not bind its sample count");
    PreparedAclOp fill("ACLNN BatchNorm sample count", aclnnInplaceFillScalarGetWorkspaceSize,
                       counter, count_.get());
    PreparedAclOp apply("ACLNN BatchNorm input gradient", aclnnBatchNormElemtBackwardGetWorkspaceSize,
        dy, input, mean, invstd, weight, sum_dy, sum_dy_xmu, counter, grad_input_->get(*a.grad_input));
    auto &workspace = GetWorkspacePool().Ensure(stream, std::max({reduce.bytes(), fill.bytes(), apply.bytes()}));
    reduce.launch(aclnnBatchNormReduceBackward, workspace.buf, stream);
    fill.launch(aclnnInplaceFillScalar, workspace.buf, stream);
    apply.launch(aclnnBatchNormElemtBackward, workspace.buf, stream);
  }

private:
  NchwTensor grad_out_, input_;
  AclTensorCache mean_, invstd_;
  std::optional<AclTensorCache> weight_;
  std::optional<NchwTensor> grad_input_;
  std::size_t channels_, vector_bytes_;
  AclTensorCache sum_dy_, sum_dy_xmu_, grad_weight_, grad_bias_, counter_;
  std::int32_t samples_;
  std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> count_;
};

class MaxPoolPlan final : public sdk::Implementation<contracts::MaxPool2d> {
public:
  MaxPoolPlan(const contracts::MaxPool2d::Args &a, const contracts::MaxPool2d::Attrs &attrs)
      : input_(a.input), out_(a.out), indices_(*a.indices), kernel_(int_array(attrs.kernel)),
        stride_(int_array(attrs.stride.empty() ? attrs.kernel : attrs.stride)),
        padding_(int_array(attrs.padding)), dilation_(int_array(attrs.dilation)) {}

  void execute(const Context &context, const contracts::MaxPool2d::Args &a,
               const contracts::MaxPool2d::Attrs &attrs) override {
    submit<aclnnMaxPool2dWithIndicesGetWorkspaceSize, aclnnMaxPool2dWithIndices>(
        context, "ACLNN MaxPool2dWithIndices", input_.get(a.input), kernel_.get(), stride_.get(),
        padding_.get(), dilation_.get(), attrs.ceil_mode, out_.get(a.out), indices_.get(*a.indices));
  }

private:
  NchwTensor input_, out_, indices_;
  IntArray kernel_, stride_, padding_, dilation_;
};

class MaxPoolBackwardPlan final : public sdk::Implementation<contracts::MaxPool2dBackward> {
public:
  MaxPoolBackwardPlan(const contracts::MaxPool2dBackward::Args &a,
                      const contracts::MaxPool2dBackward::Attrs &attrs)
      : grad_out_(a.grad_out), input_(a.input), indices_(a.indices),
        staged_indices_(a.indices, DataType::kInt32), grad_input_(a.grad_input),
        kernel_(int_array(attrs.kernel)), stride_(int_array(attrs.stride.empty() ? attrs.kernel : attrs.stride)),
        padding_(int_array(attrs.padding)), dilation_(int_array(attrs.dilation)) {}

  void execute(const Context &context, const contracts::MaxPool2dBackward::Args &a,
               const contracts::MaxPool2dBackward::Attrs &attrs) override {
    const auto extent = a.indices.numel() * sizeof(std::int32_t);
    const auto scratch = context.acquire_workspace(extent);
    if (!scratch.data || scratch.size_in_bytes < extent)
      throw std::runtime_error("Ascend MaxPool2d backward could not allocate index workspace");
    auto *staged = staged_indices_.get(scratch.data.get());
    PreparedAclOp convert("ACLNN MaxPool index conversion", aclnnCastGetWorkspaceSize,
                          indices_.get(a.indices), ACL_INT32, staged);
    PreparedAclOp backward("ACLNN MaxPool2d backward", aclnnMaxPool2dWithIndicesBackwardGetWorkspaceSize,
        grad_out_.get(a.grad_out), input_.get(a.input), staged, kernel_.get(), stride_.get(), padding_.get(),
        dilation_.get(), attrs.ceil_mode, grad_input_.get(a.grad_input));
    const auto stream = static_cast<aclrtStream>(context.stream);
    auto &workspace = GetWorkspacePool().Ensure(stream, std::max(convert.bytes(), backward.bytes()));
    convert.launch(aclnnCast, workspace.buf, stream);
    backward.launch(aclnnMaxPool2dWithIndicesBackward, workspace.buf, stream);
  }

private:
  NchwTensor grad_out_, input_, indices_, staged_indices_, grad_input_;
  IntArray kernel_, stride_, padding_, dilation_;
};

class AvgPoolPlan final : public sdk::Implementation<contracts::AvgPool2d> {
public:
  AvgPoolPlan(const contracts::AvgPool2d::Args &a, const contracts::AvgPool2d::Attrs &attrs)
      : input_(a.input), out_(a.out), kernel_(int_array(attrs.kernel)),
        stride_(int_array(attrs.stride.empty() ? attrs.kernel : attrs.stride)),
        padding_(int_array(attrs.padding)) {}

  void execute(const Context &context, const contracts::AvgPool2d::Args &a,
               const contracts::AvgPool2d::Attrs &attrs) override {
    constexpr std::int8_t keep_dtype = 0;
    submit<aclnnAvgPool2dGetWorkspaceSize, aclnnAvgPool2d>(
        context, "ACLNN AvgPool2d", input_.get(a.input), kernel_.get(), stride_.get(), padding_.get(),
        attrs.ceil_mode, attrs.count_include_pad, attrs.divisor_override.value_or(0), keep_dtype, out_.get(a.out));
  }

private:
  NchwTensor input_, out_;
  IntArray kernel_, stride_, padding_;
};

// A unit-height depthwise convolution has one filter per input channel.
template<class Args, class Attrs>
bool supported_groups(const Args &a, const Attrs &attrs) {
  return attrs.groups == 1 ||
         (attrs.groups == a.input.size(1) && a.input.size(2) == 1 &&
          a.weight.size(0) == a.input.size(1) && a.weight.size(1) == 1 && a.weight.size(2) == 1);
}

void register_vision(sdk::Registry &r) {
  using Conv = contracts::Convolution;
  const auto conv_id = std::string("ascend.aclnn.conv2d:") + Conv::hash;
  r.add<Conv>({conv_id, Conv::hash, [](const Context &c, const Conv::Args &a, const Conv::Attrs &attrs) {
    const auto dtype = a.input.dtype();
    return active_stream(c) && nchw(a.input) && nchw(a.weight) && nchw(a.out) && supported_groups(a, attrs) &&
           (dtype == DataType::kFloat32 || dtype == DataType::kBFloat16) &&
           (!a.bias || a.bias->IsContiguous())
        ? Support::Yes() : Support::No("Ascend convolution requires contiguous NCHW FP32 or BF16 with one group or single-filter depthwise 1D");
  }, [](const Context &, const Conv::Args &a, const Conv::Attrs &attrs) {
    return std::make_unique<ConvolutionPlan>(a, attrs);
  }, device});
  r.set_default<Conv>(device, conv_id);

  using ConvBackward = contracts::ConvolutionBackward;
  const auto conv_backward_id = std::string("ascend.aclnn.conv2d_backward:") + ConvBackward::hash;
  r.add<ConvBackward>({conv_backward_id, ConvBackward::hash,
      [](const Context &c, const ConvBackward::Args &a, const ConvBackward::Attrs &attrs) {
        if (!active_stream(c) || !nchw(a.grad_out) || !nchw(a.input) || !nchw(a.weight) || !supported_groups(a, attrs) ||
            (a.grad_input && !nchw(*a.grad_input)) || (a.grad_weight && !nchw(*a.grad_weight)) ||
            (a.grad_bias && !a.grad_bias->IsContiguous()))
          return Support::No("Ascend convolution backward requires contiguous NCHW FP32 with one group or single-filter depthwise 1D");
        return attrs.deterministic ? deterministic_context() : Support::Yes();
      }, [](const Context &, const ConvBackward::Args &a, const ConvBackward::Attrs &attrs) {
        return std::make_unique<ConvolutionBackwardPlan>(a, attrs);
      }, device});
  r.set_default<ConvBackward>(device, conv_backward_id);

  using Norm = contracts::BatchNormInference;
  const auto norm_id = std::string("ascend.aclnn.batch_norm_inference:") + Norm::hash;
  r.add<Norm>({norm_id, Norm::hash, [](const Context &c, const Norm::Args &a, const Norm::Attrs &attrs) {
    return active_stream(c) && nchw(a.input) && nchw(a.out) && a.input.dtype() == DataType::kFloat32 &&
           a.mean.IsContiguous() && a.variance.IsContiguous() &&
           (!a.bias || a.bias->IsContiguous()) && (!a.scale || a.scale->IsContiguous()) && attrs.epsilon > 0
        ? Support::Yes() : Support::No("Ascend BatchNorm inference requires contiguous NCHW FP32 and positive epsilon");
  }, [](const Context &, const Norm::Args &a, const Norm::Attrs &) {
    return std::make_unique<BatchNormPlan>(a);
  }, device});
  r.set_default<Norm>(device, norm_id);

  using Training = contracts::BatchNormTraining;
  const auto training_id = std::string("ascend.aclnn.batch_norm_training:") + Training::hash;
  r.add<Training>({training_id, Training::hash, [](const Context &c, const Training::Args &a, const Training::Attrs &attrs) {
    const auto epsilon = static_cast<float>(attrs.epsilon);
    return active_stream(c) && nchw(a.input) && nchw(a.out) && a.running_mean.IsContiguous() &&
           a.running_variance.IsContiguous() && a.saved_mean.IsContiguous() && a.saved_invstd.IsContiguous() &&
           (!a.weight || a.weight->IsContiguous()) && (!a.bias || a.bias->IsContiguous()) &&
           std::isfinite(epsilon) && epsilon > 0
        ? Support::Yes() : Support::No("Ascend training BatchNorm requires contiguous NCHW and finite positive FP32 epsilon");
  }, [](const Context &, const Training::Args &a, const Training::Attrs &attrs) {
    return std::make_unique<BatchNormTrainingPlan>(a, attrs);
  }, device});
  r.set_default<Training>(device, training_id);

  using Backward = contracts::BatchNormBackward;
  const auto backward_id = std::string("ascend.aclnn.batch_norm_backward:") + Backward::hash;
  r.add<Backward>({backward_id, Backward::hash, [](const Context &c, const Backward::Args &a, const Backward::Attrs &) {
    return active_stream(c) && c.acquire_workspace && nchw(a.input) && nchw(a.grad_out) &&
           a.input.numel() / a.input.size(1) <= std::numeric_limits<std::int32_t>::max() &&
           a.input.size(1) <= std::numeric_limits<std::int32_t>::max() &&
           a.saved_mean.IsContiguous() && a.saved_invstd.IsContiguous() &&
           (!a.weight || a.weight->IsContiguous()) && (!a.grad_input || nchw(*a.grad_input)) &&
           (!a.grad_weight || a.grad_weight->IsContiguous()) && (!a.grad_bias || a.grad_bias->IsContiguous())
        ? Support::Yes() : Support::No("Ascend BatchNorm backward requires contiguous NCHW, FP32 vectors and workspace");
  }, [](const Context &, const Backward::Args &a, const Backward::Attrs &) {
    return std::make_unique<BatchNormBackwardPlan>(a);
  }, device});
  r.set_default<Backward>(device, backward_id);

  using MaxPool = contracts::MaxPool2d;
  const auto max_pool_id = std::string("ascend.aclnn.max_pool2d:") + MaxPool::hash;
  r.add<MaxPool>({max_pool_id, MaxPool::hash, [](const Context &c, const MaxPool::Args &a, const MaxPool::Attrs &) {
    return active_stream(c) && nchw(a.input) && nchw(a.out) && a.input.dtype() == DataType::kFloat32 &&
           a.indices && nchw(*a.indices)
        ? Support::Yes() : Support::No("Ascend MaxPool2d requires contiguous NCHW FP32 and indices");
  }, [](const Context &, const MaxPool::Args &a, const MaxPool::Attrs &attrs) {
    return std::make_unique<MaxPoolPlan>(a, attrs);
  }, device});
  r.set_default<MaxPool>(device, max_pool_id);

  using MaxPoolBackward = contracts::MaxPool2dBackward;
  const auto pool_backward_id = std::string("ascend.aclnn.max_pool2d_backward:") + MaxPoolBackward::hash;
  r.add<MaxPoolBackward>({pool_backward_id, MaxPoolBackward::hash,
      [](const Context &c, const MaxPoolBackward::Args &a, const MaxPoolBackward::Attrs &attrs) {
        return active_stream(c) && c.acquire_workspace && nchw(a.grad_out) && nchw(a.input) &&
               nchw(a.indices) && nchw(a.grad_input) && !attrs.ceil_mode &&
               attrs.dilation[0] == 1 && attrs.dilation[1] == 1 &&
               a.input.size(2) <= std::numeric_limits<std::int32_t>::max() / a.input.size(3)
            ? Support::Yes() : Support::No("Ascend MaxPool2d backward requires contiguous NCHW, int32-range plane offsets and regular windows");
      }, [](const Context &, const MaxPoolBackward::Args &a, const MaxPoolBackward::Attrs &attrs) {
        return std::make_unique<MaxPoolBackwardPlan>(a, attrs);
      }, device});
  r.set_default<MaxPoolBackward>(device, pool_backward_id);

  using AvgPool = contracts::AvgPool2d;
  const auto avg_pool_id = std::string("ascend.aclnn.avg_pool2d:") + AvgPool::hash;
  r.add<AvgPool>({avg_pool_id, AvgPool::hash, [](const Context &c, const AvgPool::Args &a, const AvgPool::Attrs &attrs) {
    return active_stream(c) && nchw(a.input) && nchw(a.out) && a.input.dtype() == DataType::kFloat32 &&
           attrs.divisor_override.value_or(1) > 0
        ? Support::Yes() : Support::No("Ascend AvgPool2d requires contiguous NCHW FP32 and a positive divisor");
  }, [](const Context &, const AvgPool::Args &a, const AvgPool::Attrs &attrs) {
    return std::make_unique<AvgPoolPlan>(a, attrs);
  }, device});
  r.set_default<AvgPool>(device, avg_pool_id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(ascend_aclnn_vision, register_vision)
