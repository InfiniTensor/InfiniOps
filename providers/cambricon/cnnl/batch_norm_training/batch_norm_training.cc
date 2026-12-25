#include <infini/ops/contracts/batch_norm_training.h>
#include <infini/ops/contracts/batch_norm_backward.h>
#include "../common/runtime.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
using cambricon::cnnl::Descriptor;
constexpr auto device = Device::Type::kCambricon;

void check(cnnlStatus_t status, const char *operation) {
  if (status != CNNL_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": " + std::to_string(status));
}

// Until descriptor and handle lifetime after submission is documented, wait for
// this invocation even on a partial-submission error before destroying the plan.
struct QueueCompletion {
  cnrtQueue_t queue;
  bool pending = true;
  ~QueueCompletion() { if (pending) (void)cnrtQueueSync(queue); }
  void wait() {
    const auto status = cnrtQueueSync(queue);
    pending = false;
    if (status != cnrtSuccess)
      throw std::runtime_error("BatchNorm queue synchronization failed");
  }
};

Descriptor descriptor(cnnlTensorLayout_t layout, const std::array<int, 4> &shape) {
  cnnlTensorDescriptor_t raw = nullptr;
  check(cnnlCreateTensorDescriptor(&raw), "create tensor");
  Descriptor result(raw);
  check(cnnlSetTensorDescriptor(raw, layout, CNNL_DTYPE_FLOAT, 4, shape.data()), "set tensor");
  return result;
}

struct TransposeDeleter {
  void operator()(cnnlTransposeDescriptor_t value) const { if (value) cnnlDestroyTransposeDescriptor(value); }
};
using Transpose = std::unique_ptr<std::remove_pointer_t<cnnlTransposeDescriptor_t>, TransposeDeleter>;
Transpose transpose(const std::array<int, 4> &axes) {
  cnnlTransposeDescriptor_t raw = nullptr;
  check(cnnlCreateTransposeDescriptor(&raw), "create transpose");
  Transpose result(raw);
  check(cnnlSetTransposeDescriptor(raw, 4, axes.data()), "set transpose");
  return result;
}
struct ActivationDeleter {
  void operator()(cnnlActivationDescriptor_t value) const { if (value) cnnlDestroyActivationDescriptor(value); }
};
using Activation = std::unique_ptr<std::remove_pointer_t<cnnlActivationDescriptor_t>, ActivationDeleter>;
std::size_t align(std::size_t n) { return (n + 255) & ~std::size_t(255); }

template <class C> class Plan final : public sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static constexpr bool backward = std::is_same_v<C, contracts::BatchNormBackward>;
  cambricon::cnnl::Handle handle_;
  Descriptor nchw_, nhwc_, param_;
  Transpose pack_, unpack_;
  Activation activation_;
  std::size_t tensor_bytes_, channel_bytes_, scratch_bytes_ = 0;

public:
  explicit Plan(const Args &args)
      : handle_(cambricon::cnnl::create_handle<true>()),
        nchw_(descriptor(CNNL_LAYOUT_ARRAY, {int(args.input.size(0)), int(args.input.size(1)),
                                             int(args.input.size(2)), int(args.input.size(3))})),
        nhwc_(descriptor(CNNL_LAYOUT_NHWC, {int(args.input.size(0)), int(args.input.size(2)),
                                            int(args.input.size(3)), int(args.input.size(1))})),
        pack_(transpose({0, 2, 3, 1})), unpack_(transpose({0, 3, 1, 2})),
        tensor_bytes_(align(args.input.numel() * sizeof(float))),
        channel_bytes_(align(args.input.size(1) * sizeof(float))) {
    const std::int64_t channels = args.input.size(1), stride = 1;
    param_ = cambricon::cnnl::create_descriptor<true>(DataType::kFloat32, 1, &channels, &stride);
    cnnlActivationDescriptor_t raw = nullptr;
    check(cnnlCreateActivationDescriptor(&raw), "create activation");
    activation_.reset(raw);
    cnnlActivationMode_t mode = CNNL_ACTIVATION_IDENTITY;
    check(cnnlSetActivationDescAttr(raw, CNNL_ACTIVATION_MODE, &mode, sizeof(mode)), "set activation");
    std::size_t bytes = 0;
    check(cnnlGetTransposeWorkspaceSize(handle_.get(), nchw_.get(), pack_.get(), &bytes), "query pack");
    scratch_bytes_ = bytes;
    check(cnnlGetTransposeWorkspaceSize(handle_.get(), nhwc_.get(), unpack_.get(), &bytes), "query unpack");
    scratch_bytes_ = std::max(scratch_bytes_, bytes);
    if constexpr (backward)
      check(cnnlGetBatchNormBackwardWorkspaceSize(handle_.get(), nhwc_.get(), &bytes), "query backward");
    else
      check(cnnlGetBatchNormForwardWorkspaceSize(handle_.get(), nhwc_.get(), &bytes), "query forward");
    scratch_bytes_ = std::max(scratch_bytes_, bytes);
  }

  std::size_t workspace_size_in_bytes() const override {
    return (backward ? 3 : 2) * tensor_bytes_ + 3 * channel_bytes_ + scratch_bytes_;
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    check(cnnlSetQueue(handle_.get(), queue), "set queue");
    QueueCompletion completion{queue};
    auto *p = static_cast<char *>(ctx.workspace);
    auto *input = p; p += tensor_bytes_;
    auto *output = p; p += tensor_bytes_;
    char *grad = nullptr;
    if constexpr (backward) { grad = p; p += tensor_bytes_; }
    auto *weight = p; p += channel_bytes_;
    auto *bias = p; p += channel_bytes_;
    auto *extra = p; p += channel_bytes_;
    auto *scratch = p;
    const float one = 1, zero = 0;
    const void *scale = nullptr;
    if (args.weight) scale = args.weight->data();
    else {
      check(cnnlFill_v3(handle_.get(), CNNL_POINTER_MODE_HOST, &one, param_.get(), weight), "fill weight");
      scale = weight;
    }
    check(cnnlTranspose_v2(handle_.get(), pack_.get(), nchw_.get(), args.input.data(), nhwc_.get(),
                           input, scratch, scratch_bytes_), "pack input");
    if constexpr (backward) {
      check(cnnlTranspose_v2(handle_.get(), pack_.get(), nchw_.get(), args.grad_out.data(), nhwc_.get(),
                             grad, scratch, scratch_bytes_), "pack grad");
      void *gw = args.grad_weight ? const_cast<void *>(args.grad_weight->data()) : bias;
      void *gb = args.grad_bias ? const_cast<void *>(args.grad_bias->data()) : extra;
      check(cnnlBatchNormBackward_v2(handle_.get(), activation_.get(), CNNL_BATCHNORM_SPATIAL,
            CNNL_BATCHNORM_OPS_BN, nullptr, nullptr, nullptr, nullptr, nhwc_.get(), input, nullptr,
            nullptr, nhwc_.get(), grad, param_.get(), scale, nullptr, args.saved_mean.data(),
            args.saved_invstd.data(), static_cast<float>(attrs.epsilon.value_or(1e-5)), nullptr, nullptr, nhwc_.get(), output, gw, gb,
            scratch, scratch_bytes_, nullptr, 0), "batchnorm backward");
      if (args.grad_input)
        check(cnnlTranspose_v2(handle_.get(), unpack_.get(), nhwc_.get(), output, nchw_.get(),
                               const_cast<void *>(args.grad_input->data()), scratch, scratch_bytes_), "unpack grad");
    } else {
      const void *offset = nullptr;
      if (args.bias) offset = args.bias->data();
      else {
        check(cnnlFill_v3(handle_.get(), CNNL_POINTER_MODE_HOST, &zero, param_.get(), bias), "fill bias");
        offset = bias;
      }
      check(cnnlBatchNormForwardTraining_v2(handle_.get(), activation_.get(), CNNL_BATCHNORM_SPATIAL,
            CNNL_BATCHNORM_OPS_BN, nullptr, nullptr, nhwc_.get(), input, nullptr, nullptr, param_.get(),
            scale, offset, const_cast<void *>(args.running_mean.data()),
            const_cast<void *>(args.running_variance.data()), float(attrs.epsilon), float(attrs.momentum),
            nhwc_.get(), output, const_cast<void *>(args.saved_mean.data()),
            const_cast<void *>(args.saved_invstd.data()), scratch, scratch_bytes_, nullptr, 0), "batchnorm forward");
      check(cnnlTranspose_v2(handle_.get(), unpack_.get(), nhwc_.get(), output, nchw_.get(),
                             const_cast<void *>(args.out.data()), scratch, scratch_bytes_), "unpack output");
    }
    completion.wait();
  }
};

template <class C>
Support qualify(const Context &ctx, const typename C::Args &args, const typename C::Attrs &attrs) {
  int active = -1;
  if (!ctx.stream || cnrtGetDevice(&active) != cnrtSuccess || active != ctx.device.index() ||
      args.input.ndim() != 4 || !args.input.numel() || args.input.numel() > INT_MAX)
    return Support::No("CNNL BatchNorm requires current device queue and nonempty rank4");
  if constexpr (std::is_same_v<C, contracts::BatchNormBackward>) {
    if (attrs.epsilon && *attrs.epsilon != 1e-5)
      return Support::No("CNNL BatchNormBackward only qualifies explicit epsilon 1e-5");
  } else {
    const float epsilon = static_cast<float>(attrs.epsilon);
    if (!std::isfinite(epsilon) || epsilon <= 0)
      return Support::No("CNNL BatchNorm requires epsilon representable as positive FP32");
  }
  const auto valid = [](const Tensor *t) { return !t || (t->dtype() == DataType::kFloat32 && t->IsContiguous()); };
  if (!valid(&args.input) || !valid(args.weight ? &*args.weight : nullptr))
    return Support::No("CNNL BatchNorm requires contiguous FP32");
  if constexpr (std::is_same_v<C, contracts::BatchNormTraining>) {
    if (!valid(&args.out) || !valid(&args.running_mean) || !valid(&args.running_variance) ||
        !valid(&args.saved_mean) || !valid(&args.saved_invstd) || !valid(args.bias ? &*args.bias : nullptr))
      return Support::No("CNNL BatchNorm requires contiguous FP32");
  } else {
    if (!valid(&args.grad_out) || !valid(&args.saved_mean) || !valid(&args.saved_invstd) ||
        !valid(args.grad_input ? &*args.grad_input : nullptr) ||
        !valid(args.grad_weight ? &*args.grad_weight : nullptr) ||
        !valid(args.grad_bias ? &*args.grad_bias : nullptr))
      return Support::No("CNNL BatchNorm requires contiguous FP32");
  }
  return Support::Yes();
}
template <class C> void add(sdk::Registry &registry, const char *name) {
  auto id = std::string(name) + ":" + C::hash;
  registry.add<C>({id, C::hash, qualify<C>,
      [](const Context &, const typename C::Args &args, const typename C::Attrs &) {
        return std::make_unique<Plan<C>>(args);
      }, device});
  registry.set_default<C>(device, id);
}
struct cambricon_cnnl_batch_norm_training final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_batch_norm_training::publish(sdk::Registry &registry) {
  add<contracts::BatchNormTraining>(registry, "cambricon.cnnl.batch_norm_training");
  add<contracts::BatchNormBackward>(registry, "cambricon.cnnl.batch_norm_backward");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_batch_norm_training)
