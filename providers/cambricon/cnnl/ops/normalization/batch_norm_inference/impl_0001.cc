#include <infini/ops/contracts/batch_norm_inference.h>

#include "../../../common/runtime.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using cambricon::cnnl::Descriptor;
using Contract = contracts::BatchNormInference;
constexpr auto device = Device::Type::kCambricon;

void check(cnnlStatus_t status, const char *operation) {
  if (status != CNNL_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
}

Descriptor tensor_descriptor(cnnlTensorLayout_t layout, const std::array<int, 4> &shape) {
  cnnlTensorDescriptor_t raw = nullptr;
  check(cnnlCreateTensorDescriptor(&raw), "create BatchNorm tensor descriptor");
  Descriptor result(raw);
  check(cnnlSetTensorDescriptor(result.get(), layout, CNNL_DTYPE_FLOAT, shape.size(), shape.data()),
        "set BatchNorm tensor descriptor");
  return result;
}

struct TransposeDeleter {
  void operator()(cnnlTransposeDescriptor_t desc) const noexcept {
    (void)cnnlDestroyTransposeDescriptor(desc);
  }
};
using Transpose = std::unique_ptr<std::remove_pointer_t<cnnlTransposeDescriptor_t>, TransposeDeleter>;

Transpose transpose_descriptor(const std::array<int, 4> &axes) {
  cnnlTransposeDescriptor_t raw = nullptr;
  const auto status = cnnlCreateTransposeDescriptor(&raw);
  Transpose result(raw);
  check(status, "create BatchNorm transpose descriptor");
  check(cnnlSetTransposeDescriptor(result.get(), axes.size(), axes.data()), "set BatchNorm transpose axes");
  return result;
}

class BatchNormInferencePlan final : public sdk::Implementation<Contract> {
public:
  explicit BatchNormInferencePlan(const Contract::Args &args)
      : handle_(cambricon::cnnl::create_handle<true>()),
        nchw_(tensor_descriptor(CNNL_LAYOUT_ARRAY, {int(args.input.size(0)), int(args.input.size(1)),
                                                   int(args.input.size(2)), int(args.input.size(3))})),
        nhwc_(tensor_descriptor(CNNL_LAYOUT_NHWC, {int(args.input.size(0)), int(args.input.size(2)),
                                                  int(args.input.size(3)), int(args.input.size(1))})),
        to_nhwc_(transpose_descriptor({0, 2, 3, 1})),
        to_nchw_(transpose_descriptor({0, 3, 1, 2})),
        staging_bytes_((args.input.numel() * sizeof(float) + 255) & ~std::size_t(255)) {
    const std::int64_t channels = args.input.size(1), stride = 1;
    params_ = cambricon::cnnl::create_descriptor<true>(DataType::kFloat32, 1, &channels, &stride);
    std::size_t pack_bytes = 0, unpack_bytes = 0;
    check(cnnlGetTransposeWorkspaceSize(handle_.get(), nchw_.get(), to_nhwc_.get(), &pack_bytes),
          "query BatchNorm input transpose workspace");
    check(cnnlGetTransposeWorkspaceSize(handle_.get(), nhwc_.get(), to_nchw_.get(), &unpack_bytes),
          "query BatchNorm output transpose workspace");
    scratch_bytes_ = std::max(pack_bytes, unpack_bytes);
  }

  std::size_t workspace_size_in_bytes() const override { return 2 * staging_bytes_ + scratch_bytes_; }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) override {
    check(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(context.stream)), "set BatchNorm queue");
    auto *input = static_cast<char *>(context.workspace);
    auto *output = input + staging_bytes_;
    auto *scratch = output + staging_bytes_;
    check(cnnlTranspose_v2(handle_.get(), to_nhwc_.get(), nchw_.get(), args.input.data(),
                           nhwc_.get(), input, scratch, scratch_bytes_), "transpose BatchNorm input");
    check(cnnlBatchNormForwardInference(handle_.get(), nullptr, nullptr, nhwc_.get(), input, params_.get(),
                                        args.scale ? args.scale->data() : nullptr,
                                        args.bias ? args.bias->data() : nullptr, args.mean.data(),
                                        args.variance.data(), static_cast<float>(attrs.epsilon),
                                        nhwc_.get(), output), "submit CNNL BatchNorm inference");
    check(cnnlTranspose_v2(handle_.get(), to_nchw_.get(), nhwc_.get(), output, nchw_.get(),
                           const_cast<void *>(args.out.data()), scratch, scratch_bytes_),
          "transpose BatchNorm output");
  }

private:
  cambricon::cnnl::Handle handle_;
  Descriptor nchw_, nhwc_;
  Transpose to_nhwc_, to_nchw_;
  const std::size_t staging_bytes_;
  Descriptor params_;
  std::size_t scratch_bytes_{};
};

Support qualify(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  int active = -1;
  if (!context.stream || cnrtGetDevice(&active) != cnrtSuccess || active != context.device.index())
    return Support::No("CNNL BatchNorm inference requires the current device and queue");
  const auto eps = static_cast<float>(attrs.epsilon);
  if (args.input.ndim() != 4 || !args.input.numel() || args.input.numel() > INT_MAX ||
      !std::isfinite(eps) || eps <= 0)
    return Support::No("CNNL BatchNorm inference requires nonempty NCHW and a positive FP32 epsilon");
  for (const auto *tensor : {&args.input, &args.out, &args.mean, &args.variance,
                            args.scale ? &*args.scale : nullptr, args.bias ? &*args.bias : nullptr}) {
    if (tensor && (!tensor->IsContiguous() || tensor->dtype() != DataType::kFloat32))
      return Support::No("CNNL BatchNorm inference requires FP32 contiguous tensors");
  }
  return Support::Yes();
}

void register_provider(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.batch_norm_inference:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, qualify,
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return std::make_unique<BatchNormInferencePlan>(args);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(cambricon_cnnl_batch_norm_inference, register_provider)
