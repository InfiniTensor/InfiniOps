#include <infini/ops/contracts/conv2d.h>

#include "../common/runtime.h"

#include <algorithm>
#include <array>
#include <climits>
#include <memory>

namespace {
using namespace infini::ops;
using cambricon::cnnl::Descriptor;
using Contract = contracts::Conv2d;
constexpr auto device = Device::Type::kCambricon;

void check(cnnlStatus_t status, const char *operation) {
  cambricon::cnnl::check<true>(status == CNNL_STATUS_SUCCESS, operation);
}

Descriptor descriptor(cnnlTensorLayout_t layout, const std::array<int, 4> &dims) {
  cnnlTensorDescriptor_t raw = nullptr;
  check(cnnlCreateTensorDescriptor(&raw), "create Conv2d tensor descriptor");
  Descriptor result(raw);
  check(cnnlSetTensorDescriptor(result.get(), layout, CNNL_DTYPE_FLOAT, dims.size(), dims.data()),
        "set Conv2d tensor descriptor");
  return result;
}

std::array<int, 4> nchw_shape(const Tensor &tensor) {
  return {int(tensor.size(0)), int(tensor.size(1)), int(tensor.size(2)), int(tensor.size(3))};
}

std::array<int, 4> nhwc_shape(const std::array<int, 4> &shape) {
  return {shape[0], shape[2], shape[3], shape[1]};
}

std::size_t staging_bytes(const Tensor &tensor) {
  constexpr std::size_t alignment = 256;
  return (tensor.numel() * sizeof(float) + alignment - 1) & ~(alignment - 1);
}

class Conv2dPlan final : public sdk::Implementation<Contract> {
public:
  Conv2dPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : handle_(cambricon::cnnl::create_handle<true>()),
        input_(descriptor(CNNL_LAYOUT_ARRAY, nchw_shape(args.input))),
        weight_(descriptor(CNNL_LAYOUT_ARRAY, nchw_shape(args.weight))),
        output_(descriptor(CNNL_LAYOUT_ARRAY, nchw_shape(args.out))),
        input_nhwc_(descriptor(CNNL_LAYOUT_NHWC, nhwc_shape(nchw_shape(args.input)))),
        weight_ohwi_(descriptor(CNNL_LAYOUT_NHWC, nhwc_shape(nchw_shape(args.weight)))),
        output_nhwc_(descriptor(CNNL_LAYOUT_NHWC, nhwc_shape(nchw_shape(args.out)))),
        weight_offset_(staging_bytes(args.input)),
        // The NCHW result before adding bias can reuse the packed operands
        // after convolution. Keep it disjoint from the NHWC result.
        output_offset_(std::max(weight_offset_ + staging_bytes(args.weight),
                                args.bias ? staging_bytes(args.out) : std::size_t{0})),
        scratch_offset_(output_offset_ + staging_bytes(args.out)) {
    try {
      const int to_nhwc[] = {0, 2, 3, 1};
      const int to_nchw[] = {0, 3, 1, 2};
      check(cnnlCreateTransposeDescriptor(&to_nhwc_), "create NHWC transpose");
      check(cnnlCreateTransposeDescriptor(&to_nchw_), "create NCHW transpose");
      check(cnnlSetTransposeDescriptor(to_nhwc_, 4, to_nhwc), "set NHWC transpose");
      check(cnnlSetTransposeDescriptor(to_nchw_, 4, to_nchw), "set NCHW transpose");

      check(cnnlCreateConvolutionDescriptor(&convolution_), "create CNNL convolution descriptor");
      const int pad_h = int(attrs.padding[0]), pad_w = int(attrs.padding[1]);
      const int padding[] = {pad_h, pad_h, pad_w, pad_w};
      const int stride[] = {int(attrs.stride[0]), int(attrs.stride[1])};
      const int dilation[] = {int(attrs.dilation[0]), int(attrs.dilation[1])};
      check(cnnlSetConvolutionDescriptor(convolution_, 4, padding, stride, dilation, 1, CNNL_DTYPE_FLOAT),
            "set CNNL convolution descriptor");
      check(cnnlSetConvolutionDescriptorAllowTF32(convolution_, 0), "disable CNNL convolution TF32");

      std::size_t input_bytes = 0, weight_bytes = 0, output_bytes = 0, convolution_bytes = 0;
      check(cnnlGetTransposeWorkspaceSize(handle_.get(), input_.get(), to_nhwc_, &input_bytes),
            "query input transpose workspace");
      check(cnnlGetTransposeWorkspaceSize(handle_.get(), weight_.get(), to_nhwc_, &weight_bytes),
            "query weight transpose workspace");
      check(cnnlGetTransposeWorkspaceSize(handle_.get(), output_nhwc_.get(), to_nchw_, &output_bytes),
            "query output transpose workspace");
      check(cnnlGetConvolutionForwardWorkspaceSize(
                handle_.get(), input_nhwc_.get(), weight_ohwi_.get(), output_nhwc_.get(),
                nullptr, convolution_, CNNL_CONVOLUTION_FWD_ALGO_DIRECT, &convolution_bytes),
            "query CNNL convolution workspace");
      scratch_bytes_ = std::max({input_bytes, weight_bytes, output_bytes, convolution_bytes});
      if (args.bias) {
        bias_ = descriptor(CNNL_LAYOUT_ARRAY, {1, int(args.out.size(1)), 1, 1});
        check(cnnlCreateOpTensorDescriptor(&add_), "create Conv2d bias add");
        check(cnnlSetOpTensorDescriptor(add_, CNNL_OP_TENSOR_ADD, CNNL_DTYPE_FLOAT, CNNL_PROPAGATE_NAN),
              "set Conv2d bias add");
        check(cnnlGetOpTensorWorkspaceSize(handle_.get(), output_.get(), bias_.get(), output_.get(),
                                          &add_bytes_), "query Conv2d bias workspace");
      }
    } catch (...) {
      destroy_descriptors();
      throw;
    }
  }

  ~Conv2dPlan() override { destroy_descriptors(); }
  std::size_t workspace_size_in_bytes() const override {
    return scratch_offset_ + std::max(scratch_bytes_, add_bytes_);
  }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    const auto queue = static_cast<cnrtQueue_t>(context.stream);
    check(cnnlSetQueue(handle_.get(), queue), "set CNNL convolution queue");
    auto *input = static_cast<char *>(context.workspace);
    auto *weight = input + weight_offset_;
    auto *output = input + output_offset_;
    auto *scratch = input + scratch_offset_;
    check(cnnlTranspose_v2(handle_.get(), to_nhwc_, input_.get(), args.input.data(), input_nhwc_.get(),
                           input, scratch, scratch_bytes_), "transpose CNNL convolution input");
    check(cnnlTranspose_v2(handle_.get(), to_nhwc_, weight_.get(), args.weight.data(), weight_ohwi_.get(),
                           weight, scratch, scratch_bytes_), "transpose CNNL convolution weight");
    check(cnnlConvolutionForward(
              handle_.get(), convolution_, CNNL_CONVOLUTION_FWD_ALGO_DIRECT, nullptr,
              input_nhwc_.get(), input, weight_ohwi_.get(), weight, nullptr, nullptr, scratch,
              scratch_bytes_, nullptr, output_nhwc_.get(), output),
          "submit CNNL convolution");
    auto *out = const_cast<void *>(args.out.data());
    check(cnnlTranspose_v2(handle_.get(), to_nchw_, output_nhwc_.get(), output, output_.get(),
                           add_ ? input : out, scratch, scratch_bytes_),
          "transpose CNNL convolution output");
    if (add_) {
      // Preserve the original DIRECT reduction. Add the FP32 bias once
      // after rounding, on the same queue, using the current plan bindings.
      constexpr float one = 1.f, zero = 0.f;
      check(cnnlOpTensor(handle_.get(), add_, &one, output_.get(), input, &one, bias_.get(),
                         args.bias->data(), scratch, add_bytes_, &zero, output_.get(), out),
            "add Conv2d channel bias");
    }
  }

private:
  void destroy_descriptors() noexcept {
    if (add_) cnnlDestroyOpTensorDescriptor(add_);
    if (convolution_) cnnlDestroyConvolutionDescriptor(convolution_);
    if (to_nhwc_) cnnlDestroyTransposeDescriptor(to_nhwc_);
    if (to_nchw_) cnnlDestroyTransposeDescriptor(to_nchw_);
  }

  cambricon::cnnl::Handle handle_;
  Descriptor input_, weight_, output_, input_nhwc_, weight_ohwi_, output_nhwc_, bias_;
  cnnlOpTensorDescriptor_t add_{};
  cnnlTransposeDescriptor_t to_nhwc_{}, to_nchw_{};
  cnnlConvolutionDescriptor_t convolution_{};
  const std::size_t weight_offset_, output_offset_, scratch_offset_;
  std::size_t scratch_bytes_{}, add_bytes_{};
};

Support qualify(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  if (attrs.groups != 1)
    return Support::No("CNNL Conv2d requires groups=1");
  // The contract checks the FP32 dtype, [Cout] shape and aliasing.
  if (args.bias && !args.bias->IsContiguous())
    return Support::No("CNNL Conv2d requires contiguous bias");
  for (const auto *tensor : {&args.input, &args.weight, &args.out}) {
    if (!tensor->IsContiguous() || !tensor->numel() || tensor->numel() > INT_MAX)
      return Support::No("CNNL Conv2d requires nonempty contiguous tensors within int32 geometry");
    for (auto extent : tensor->shape()) {
      if (extent == 0 || extent > INT_MAX)
        return Support::No("CNNL Conv2d dimensions must fit positive int32");
    }
  }
  for (const auto *pair : {&attrs.stride, &attrs.padding, &attrs.dilation}) {
    if (std::any_of(pair->begin(), pair->end(), [](auto value) { return value < 0 || value > INT_MAX; }))
      return Support::No("CNNL Conv2d stride, padding or dilation is outside int32 range");
  }
  int active = -1;
  if (cnrtGetDevice(&active) != cnrtSuccess || active != context.device.index())
    return Support::No("CNNL Conv2d requires the current device");
  return Support::Yes();
}

struct cambricon_cnnl_conv2d final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_conv2d::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.conv2d:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, qualify,
    [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
      return std::make_unique<Conv2dPlan>(args, attrs);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_conv2d)
