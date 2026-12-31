#include <infini/ops/contracts/convolution_backward.h>

#include "../common/runtime.h"
#include "../common/workspace.h"
#include "../gemm/submission.h"
#include "../copy/submission.h"

#include "rgb_dw.h"

#include <algorithm>
#include <initializer_list>
#include <optional>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using cambricon::cnnl::Descriptor;
using Contract = contracts::ConvolutionBackward;
constexpr auto device = Device::Type::kCambricon;
constexpr std::size_t alignment = 256;

void check(cnnlStatus_t status, const char *operation) {
  if (status != CNNL_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ":" + std::to_string(status));
}

Descriptor descriptor(cnnlTensorLayout_t layout, std::initializer_list<int> dims) {
  cnnlTensorDescriptor_t raw = nullptr;
  check(cnnlCreateTensorDescriptor(&raw), "create tensor");
  Descriptor result(raw);
  check(cnnlSetTensorDescriptor(raw, layout, CNNL_DTYPE_FLOAT, dims.size(), dims.begin()),
        "set tensor");
  return result;
}

Descriptor nchw_descriptor(const Tensor &tensor) {
  return descriptor(CNNL_LAYOUT_ARRAY, {int(tensor.size(0)), int(tensor.size(1)),
                                        int(tensor.size(2)), int(tensor.size(3))});
}

Descriptor nhwc_descriptor(const Tensor &tensor) {
  return descriptor(CNNL_LAYOUT_NHWC, {int(tensor.size(0)), int(tensor.size(2)),
                                       int(tensor.size(3)), int(tensor.size(1))});
}

struct TransposeDeleter {
  void operator()(cnnlTransposeDescriptor_t desc) const {
    if (desc) cnnlDestroyTransposeDescriptor(desc);
  }
};
using Transpose = std::unique_ptr<std::remove_pointer_t<cnnlTransposeDescriptor_t>,
                                  TransposeDeleter>;

Transpose transpose_descriptor(std::initializer_list<int> axes) {
  cnnlTransposeDescriptor_t raw = nullptr;
  check(cnnlCreateTransposeDescriptor(&raw), "create transpose");
  Transpose result(raw);
  check(cnnlSetTransposeDescriptor(raw, axes.size(), axes.begin()), "set transpose");
  return result;
}

struct ConvolutionDeleter {
  void operator()(cnnlConvolutionDescriptor_t desc) const {
    if (desc) cnnlDestroyConvolutionDescriptor(desc);
  }
};
using Convolution = std::unique_ptr<std::remove_pointer_t<cnnlConvolutionDescriptor_t>,
                                    ConvolutionDeleter>;

struct ReduceDeleter {
  void operator()(cnnlReduceDescriptor_t desc) const {
    if (desc) cnnlDestroyReduceDescriptor(desc);
  }
};
using Reduce = std::unique_ptr<std::remove_pointer_t<cnnlReduceDescriptor_t>, ReduceDeleter>;

std::size_t staging_bytes(const Tensor &tensor) {
  return (tensor.numel() * sizeof(float) + alignment - 1) & ~(alignment - 1);
}

// Bindings and scratch addresses may change between calls to a prepared plan.
void check_backward_workspace(const Context &ctx, std::size_t bytes, const Contract::Args &a) {
  cambricon::cnnl::check_workspace(ctx, bytes, {&a.input, &a.weight, &a.grad_out,
      a.grad_input ? &*a.grad_input : nullptr, a.grad_weight ? &*a.grad_weight : nullptr,
      a.grad_bias ? &*a.grad_bias : nullptr});
}

// Plans and temporary storage are not retained after execute. Drain even on error so
// CNNL descriptors, handle and workspace outlive all work submitted to this queue.
struct QueueDrain {
  cnrtQueue_t queue;
  bool done = false;
  ~QueueDrain() {
    if (!done) (void)cnrtQueueSync(queue);
  }
};

// CNNL 2.2.14 DIRECT on MLU590-M9D returned scratch-dependent dW.
// For non-overlapping, unpadded patches the packed matrix never exceeds
// the original input size. Ignore unused edge pixels as in forward.
// Do not infer a lower input precision from FP32 values.
bool patch_gemm(const Contract::Args &a, const Contract::Attrs &attrs) {
  if (!a.grad_weight || attrs.groups != 1)
    return false;
  for (int d = 0; d < 2; ++d) {
    const auto kernel = a.weight.size(d + 2);
    if (attrs.stride[d] != static_cast<std::int64_t>(kernel) ||
        attrs.padding[d] || attrs.dilation[d] != 1)
      return false;
  }
  return true;
}

bool single_tiled(const Contract::Args &a) {
  return a.input.size(0) == 1 && a.input.size(2) % a.weight.size(2) == 0 &&
         a.input.size(3) % a.weight.size(3) == 0;
}

bool fp32_allowed() {
  const char *value = std::getenv("CAMBRICON_TF32_OVERRIDE");
  return !value || std::strcmp(value, "0") == 0;
}

void configure_fp32(cnnlMatMulDescriptor_t desc) {
  const cnnlDataType_t compute = CNNL_DTYPE_FLOAT;
  const std::int32_t tf32 = 0;
  check(cnnlSetMatMulDescAttr(desc, CNNL_MATMUL_DESC_COMPUTE_TYPE, &compute,
                              sizeof(compute)), "set patch compute type");
  check(cnnlSetMatMulDescAttr(desc, CNNL_MATMUL_ALLOW_TF32, &tf32,
                              sizeof(tf32)), "disable patch TF32");
}

struct PatchProduct {
  Descriptor source, target;
  Transpose pack;
  std::optional<cambricon::CopySubmission<true>> gather;
  std::size_t positions, taps;
  cambricon::GemmSubmission<true> gemm;

  // Single-image contiguous NCHW is already [O,P]. For multiple
  // images use the existing NHWC staging as a transposed [P,O] view.
  Tensor gradient(const Contract::Args &a, void *nhwc) const {
    const auto channels = a.weight.size(0);
    if (a.input.size(0) == 1)
      return {nullptr, {channels, positions}, DataType::kFloat32, a.input.device()};
    return {nhwc, {channels, positions}, DataType::kFloat32, a.input.device(),
            {1, static_cast<std::int64_t>(channels)}};
  }

  explicit PatchProduct(const Contract::Args &a)
      : positions(a.grad_out.numel() / a.weight.size(0)),
        taps(a.weight.numel() / a.weight.size(0)),
        gemm(gradient(a, nullptr),
             {nullptr, {positions, taps}, DataType::kFloat32, a.input.device()},
             {nullptr, {a.weight.size(0), taps}, DataType::kFloat32, a.input.device()},
             configure_fp32) {
    const auto &x = a.input;
    const auto r = a.grad_out.size(2), s = a.grad_out.size(3), c = x.size(1);
    const auto kh = a.weight.size(2), kw = a.weight.size(3);
    if (single_tiled(a)) {
      source = descriptor(CNNL_LAYOUT_ARRAY, {int(c), int(r), int(kh), int(s), int(kw)});
      target = descriptor(CNNL_LAYOUT_ARRAY, {int(r), int(s), int(c), int(kh), int(kw)});
      pack = transpose_descriptor({1, 3, 0, 2, 4});
    } else {
      // The row and image pitch include any trailing pixels. Copy only
      // covered taps in [N,R,S,C,Kh,Kw] order, including the batch axis.
      const std::int64_t w = x.size(3), plane = x.size(2) * w;
      const Tensor::Strides strides{static_cast<std::int64_t>(c) * plane,
          static_cast<std::int64_t>(kh) * w, static_cast<std::int64_t>(kw), plane, w, 1};
      gather.emplace(DataType::kFloat32, strides, Tensor{nullptr,
          {x.size(0), r, s, c, kh, kw}, DataType::kFloat32, x.device()});
    }
  }
};

#ifdef INFINIOPS_CAMBRICON_RGB_DW
bool use_ordered_rgb(const Contract::Args &a, const Contract::Attrs &attrs) {
  // Only the ordered kernel is certified deterministic. Its first transfer
  // reads a full chunk and the per-tap storage is bounded by NRAM.
  const auto positions = a.grad_out.size(2) * a.grad_out.size(3);
  if (a.grad_input || a.input.size(1) != 3 || a.weight.size(0) != 1024 ||
      a.weight.size(2) != 14 || a.weight.size(3) != 14 ||
      positions < cambricon::rgb_dw::chunk || positions > cambricon::rgb_dw::max_positions ||
      !patch_gemm(a, attrs) || !single_tiled(a))
    return false;
  // Preserve the original device certification for the optional BANG kernel.
  int major, minor, patch;
  cnnlGetLibVersion(&major, &minor, &patch);
  if (major != 2 || minor != 2 || patch != 14) return false;
  cnrtDeviceProp_t prop{};
  if (cnrtGetDeviceProperties(&prop, int(a.input.device().index())) != cnrtSuccess)
    throw std::runtime_error("cannot identify device for CNNL patch backward");
  return std::strcmp(prop.name, "MLU590-M9D") == 0;
}

class OrderedRgbPlan final : public sdk::Implementation<Contract> {
  int rows_, cols_;

public:
  explicit OrderedRgbPlan(const Contract::Args &a)
      : rows_(int(a.grad_out.size(2))), cols_(int(a.grad_out.size(3))) {}

  std::size_t workspace_size_in_bytes() const override {
    return rows_ * cols_ * cambricon::rgb_dw::pitch * sizeof(float);
  }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    check_backward_workspace(ctx, workspace_size_in_bytes(), a);
    auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    QueueDrain drain{queue};
    cambricon::rgb_dw::launch(static_cast<const float *>(a.input.data()),
        static_cast<const float *>(a.grad_out.data()),
        static_cast<float *>(const_cast<void *>(a.grad_weight->data())),
        a.grad_bias ? static_cast<float *>(const_cast<void *>(a.grad_bias->data())) : nullptr,
        static_cast<float *>(ctx.workspace), rows_, cols_, queue);
    const auto status = cnrtQueueSync(queue);
    drain.done = true;
    if (status != cnrtSuccess)
      throw std::runtime_error("RGB backward synchronization failed");
  }
};
#endif

class ConvolutionBackwardPlan final : public sdk::Implementation<Contract> {
public:
  ConvolutionBackwardPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : handle_(cambricon::cnnl::create_handle<true>()),
        input_(nchw_descriptor(args.input)), weight_(nchw_descriptor(args.weight)),
        grad_out_(nchw_descriptor(args.grad_out)), input_nhwc_(nhwc_descriptor(args.input)),
        weight_ohwi_(nhwc_descriptor(args.weight)), grad_out_nhwc_(nhwc_descriptor(args.grad_out)),
        to_nhwc_(transpose_descriptor({0, 2, 3, 1})),
        to_nchw_(transpose_descriptor({0, 3, 1, 2})), input_bytes_(staging_bytes(args.input)),
        weight_bytes_(staging_bytes(args.weight)), grad_out_bytes_(staging_bytes(args.grad_out)) {
    if (patch_gemm(args, attrs)) {
      product_.emplace(args);
      // dW needs only the packed input and shared scratch. Other outputs
      // keep the pre-existing convolution and reduction implementations.
      if (!args.grad_input) weight_bytes_ = 0;
      if (!args.grad_input && !args.grad_bias && args.input.size(0) == 1) grad_out_bytes_ = 0;
    }
    if (!product_ && args.grad_weight) {
      // DIRECT with OHWI output also depends on prior scratch contents
      // for overlapping or padded filters. Ask CNNL for HWCN directly
      // and transpose to OIHW ourselves. Preserve the separate grouped
      // depthwise path, and never reinterpret the weights used by dX.
      const auto &w = args.weight;
      if (attrs.groups == 1) {
        filter_out_ = descriptor(CNNL_LAYOUT_HWCN,
            {int(w.size(2)), int(w.size(3)), int(w.size(1)), int(w.size(0))});
        filter_transpose_ = transpose_descriptor({3, 2, 0, 1});
      } else {
        filter_out_ = nhwc_descriptor(w);
        filter_transpose_ = transpose_descriptor({0, 3, 1, 2});
      }
    }
    init_convolution(attrs);
    init_reduce(args);
    query_workspace(args);
  }

  std::size_t workspace_size_in_bytes() const override {
    return (product_ ? 1 : 2) * (input_bytes_ + weight_bytes_) + grad_out_bytes_ +
           scratch_bytes_;
  }

  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    check_backward_workspace(ctx, workspace_size_in_bytes(), args);
    if (product_ && !fp32_allowed())
      throw std::invalid_argument("patch dW requires full FP32");
    auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    check(cnnlSetQueue(handle_.get(), queue), "set queue");
    QueueDrain drain{queue};

    auto *cursor = static_cast<char *>(ctx.workspace);
    auto *input = cursor; cursor += input_bytes_;
    auto *weight = cursor; cursor += weight_bytes_;
    auto *grad_out = cursor; cursor += grad_out_bytes_;
    // In the GEMM case dX is unpacked on this queue before packing input.
    auto *grad_input = product_ ? input : cursor;
    if (!product_) cursor += input_bytes_;
    auto *grad_weight = cursor;
    if (!product_) cursor += weight_bytes_;
    auto *scratch = cursor;

    if (grad_out_bytes_)
      transpose(to_nhwc_.get(), grad_out_, args.grad_out.data(), grad_out_nhwc_, grad_out, scratch);
    if (args.grad_input) {
      transpose(to_nhwc_.get(), weight_, args.weight.data(), weight_ohwi_, weight, scratch);
      check(cnnlConvolutionBackwardData(handle_.get(), nullptr, weight_ohwi_.get(), weight,
              grad_out_nhwc_.get(), grad_out, convolution_.get(), CNNL_CONVOLUTION_BWD_DATA_ALGO_DIRECT,
              scratch, scratch_bytes_, nullptr, input_nhwc_.get(), grad_input), "dx");
      transpose(to_nchw_.get(), input_nhwc_, grad_input, input_,
                const_cast<void *>(args.grad_input->data()), scratch);
    }
    if (product_) {
      // GEMM writes [O,C*Kh*Kw] directly into the current dW binding.
      auto &p = *product_;
      Tensor patches{input, {p.positions, p.taps}, DataType::kFloat32, args.input.device()};
      if (p.gather) {
        const auto bytes = p.gather->workspace_size_in_bytes();
        p.gather->execute(queue, bytes ? scratch : nullptr, bytes, args.input, patches);
      } else {
        transpose(p.pack.get(), p.source, args.input.data(), p.target, input, scratch);
      }
      const auto bytes = p.gemm.workspace_size_in_bytes();
      if (args.input.size(0) == 1)
        p.gemm.execute(queue, bytes ? scratch : nullptr, bytes, args.grad_out,
                       patches, *args.grad_weight, 1.f, 0.f);
      else
        p.gemm.execute(queue, bytes ? scratch : nullptr, bytes, p.gradient(args, grad_out),
                       patches, *args.grad_weight, 1.f, 0.f);
    } else if (args.grad_weight) {
      transpose(to_nhwc_.get(), input_, args.input.data(), input_nhwc_, input, scratch);
      check(cnnlConvolutionBackwardFilter(handle_.get(), nullptr, input_nhwc_.get(), input,
              grad_out_nhwc_.get(), grad_out, convolution_.get(), CNNL_CONVOLUTION_BWD_FILTER_ALGO_DIRECT,
              scratch, scratch_bytes_, nullptr, filter_out_.get(), grad_weight), "dw");
      transpose(filter_transpose_.get(), filter_out_, grad_weight, weight_,
                const_cast<void *>(args.grad_weight->data()), scratch);
    }
    if (args.grad_bias)
      check(cnnlReduce_v2(handle_.get(), reduce_.get(), reduce_input_.get(), grad_out,
              nullptr, nullptr, scratch, scratch_bytes_, reduce_output_.get(),
              const_cast<void *>(args.grad_bias->data()), nullptr, nullptr), "db");

    const auto status = cnrtQueueSync(queue);
    drain.done = true;
    if (status != cnrtSuccess)
      throw std::runtime_error("CNNL convolution backward queue synchronization failed: " +
                               std::to_string(int(status)));
  }

private:
  void init_convolution(const Contract::Attrs &attrs) {
    cnnlConvolutionDescriptor_t raw = nullptr;
    check(cnnlCreateConvolutionDescriptor(&raw), "create convolution");
    convolution_.reset(raw);
    int padding[] = {int(attrs.padding[0]), int(attrs.padding[0]),
                     int(attrs.padding[1]), int(attrs.padding[1])};
    int stride[] = {int(attrs.stride[0]), int(attrs.stride[1])};
    int dilation[] = {int(attrs.dilation[0]), int(attrs.dilation[1])};
    check(cnnlSetConvolutionDescriptor(raw, 4, padding, stride, dilation, int(attrs.groups), CNNL_DTYPE_FLOAT),
          "set convolution");
    check(cnnlSetConvolutionDescriptorAllowTF32(raw, 0), "disable tf32");
  }

  void init_reduce(const Contract::Args &args) {
    cnnlReduceDescriptor_t raw = nullptr;
    check(cnnlCreateReduceDescriptor(&raw), "create reduce");
    reduce_.reset(raw);
    int axis = 0;
    check(cnnlSetReduceDescriptor_v2(raw, &axis, 1, CNNL_REDUCE_ADD, CNNL_DTYPE_FLOAT,
            CNNL_PROPAGATE_NAN, CNNL_REDUCE_NO_INDICES, CNNL_32BIT_INDICES, 0), "set reduce");
    int channels = int(args.grad_out.size(1));
    int rows = int(args.grad_out.numel() / channels);
    reduce_input_ = descriptor(CNNL_LAYOUT_ARRAY, {rows, channels});
    reduce_output_ = descriptor(CNNL_LAYOUT_ARRAY, {1, channels});
  }

  void query_workspace(const Contract::Args &args) {
    std::size_t bytes = 0;
    auto update = [&](cnnlStatus_t status, const char *label) {
      check(status, label);
      scratch_bytes_ = std::max(scratch_bytes_, bytes);
    };
    if (grad_out_bytes_)
      update(cnnlGetTransposeWorkspaceSize(handle_.get(), grad_out_.get(), to_nhwc_.get(), &bytes), "g pack");
    if (args.grad_input) {
      update(cnnlGetTransposeWorkspaceSize(handle_.get(), weight_.get(), to_nhwc_.get(), &bytes), "w pack");
      update(cnnlGetTransposeWorkspaceSize(handle_.get(), input_nhwc_.get(), to_nchw_.get(), &bytes), "x unpack");
    }
    if (!product_ && args.grad_weight) {
      update(cnnlGetTransposeWorkspaceSize(handle_.get(), input_.get(), to_nhwc_.get(), &bytes), "x pack");
      update(cnnlGetTransposeWorkspaceSize(handle_.get(), filter_out_.get(),
              filter_transpose_.get(), &bytes), "w unpack");
    }
    if (args.grad_input)
      update(cnnlGetConvolutionBackwardDataWorkspaceSize(handle_.get(), weight_ohwi_.get(),
              grad_out_nhwc_.get(), convolution_.get(), input_nhwc_.get(),
              CNNL_CONVOLUTION_BWD_DATA_ALGO_DIRECT, &bytes), "dx workspace");
    if (product_) {
      if (product_->gather)
        scratch_bytes_ = std::max(scratch_bytes_, product_->gather->workspace_size_in_bytes());
      else
        update(cnnlGetTransposeWorkspaceSize(handle_.get(), product_->source.get(),
                product_->pack.get(), &bytes), "patch pack");
      scratch_bytes_ = std::max(scratch_bytes_, product_->gemm.workspace_size_in_bytes());
    } else if (args.grad_weight)
      update(cnnlGetConvolutionBackwardFilterWorkspaceSize(handle_.get(), input_nhwc_.get(),
              grad_out_nhwc_.get(), filter_out_.get(), convolution_.get(),
              CNNL_CONVOLUTION_BWD_FILTER_ALGO_DIRECT, &bytes), "dw workspace");
    if (args.grad_bias)
      update(cnnlGetReduceOpWorkspaceSize_v2(handle_.get(), reduce_input_.get(), reduce_output_.get(),
              nullptr, reduce_.get(), &bytes), "db workspace");
  }

  void transpose(cnnlTransposeDescriptor_t operation, const Descriptor &source_desc, const void *source,
                 const Descriptor &target_desc, void *target, void *scratch) {
    check(cnnlTranspose_v2(handle_.get(), operation, source_desc.get(), source, target_desc.get(),
                           target, scratch, scratch_bytes_), "transpose");
  }

  cambricon::cnnl::Handle handle_;
  Descriptor input_, weight_, grad_out_, input_nhwc_, weight_ohwi_, grad_out_nhwc_;
  Descriptor reduce_input_, reduce_output_, filter_out_;
  Transpose filter_transpose_;
  Transpose to_nhwc_, to_nchw_;
  Convolution convolution_;
  Reduce reduce_;
  std::optional<PatchProduct> product_;
  std::size_t input_bytes_, weight_bytes_, grad_out_bytes_, scratch_bytes_ = 0;
};

Support qualify(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
  if (attrs.groups != 1 && (attrs.groups <= 0 || attrs.groups > INT_MAX ||
      args.weight.size(1) != 1 || args.input.size(1) != std::size_t(attrs.groups) ||
      args.weight.size(0) != args.input.size(1) || args.input.size(2) != 1 ||
      args.weight.size(2) != 1 || args.grad_bias))
    return Support::No("CNNL grouped backward requires depthwise rows without bias");
  int active = -1;
  if (ctx.device.type() != device || !ctx.stream ||
      cnrtGetDevice(&active) != cnrtSuccess || active != ctx.device.index())
    return Support::No("CNNL backward requires Cambricon and current queue");
  for (const auto *tensor : {&args.input, &args.weight, &args.grad_out,
                             args.grad_input ? &*args.grad_input : nullptr,
                             args.grad_weight ? &*args.grad_weight : nullptr,
                             args.grad_bias ? &*args.grad_bias : nullptr}) {
    if (!tensor) continue;
    if (tensor->device() != ctx.device || !tensor->IsContiguous() || !tensor->numel() ||
        tensor->numel() > INT_MAX || tensor->dtype() != DataType::kFloat32)
      return Support::No("CNNL backward requires same-device nonempty contiguous FP32 int32 size");
    for (auto extent : tensor->shape())
      if (extent <= 0 || extent > INT_MAX)
        return Support::No("CNNL backward dimension outside positive int32 range");
  }
  for (const auto *parameter : {&attrs.stride, &attrs.padding, &attrs.dilation})
    for (auto value : *parameter)
      if (value < 0 || value > INT_MAX)
        return Support::No("CNNL convolution parameter outside int32 range");
  // Neither the matrix product nor CNNL backward certifies reproducibility.
#ifdef INFINIOPS_CAMBRICON_RGB_DW
  if (attrs.deterministic && !use_ordered_rgb(args, attrs))
    return Support::No("deterministic backward requires the ordered RGB kernel");
#else
  if (attrs.deterministic)
    return Support::No("CNNL direct backward not certified deterministic");
#endif
  if (!attrs.deterministic && !fp32_allowed() && patch_gemm(args, attrs))
    return Support::No("CNNL patch dW requires CAMBRICON_TF32_OVERRIDE unset or 0");
  return Support::Yes();
}

struct cambricon_cnnl_convolution_backward final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_convolution_backward::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.convolution_backward:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, qualify,
    [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs)
        -> std::unique_ptr<sdk::Implementation<Contract>> {
#ifdef INFINIOPS_CAMBRICON_RGB_DW
      if (attrs.deterministic) return std::make_unique<OrderedRgbPlan>(args);
#endif
      return std::make_unique<ConvolutionBackwardPlan>(args, attrs);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_convolution_backward)
