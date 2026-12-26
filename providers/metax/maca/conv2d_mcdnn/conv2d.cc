#include <infini/ops/contracts/conv2d.h>
#include "../common/primary_handle.h"

#include <mcdnn/mcdnn.h>
#include <climits>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Conv2d;
constexpr auto device = Device::Type::kMetax;

struct DnnLibrary {
  using Handle = mcdnnHandle_t;
  static constexpr const char *name = "mcDNN Conv2d";
  static constexpr auto success = MCDNN_STATUS_SUCCESS;
  static constexpr auto create = mcdnnCreate;
  static constexpr auto destroy = mcdnnDestroy;
};

void check(mcdnnStatus_t status, const char *what) {
  if (status != MCDNN_STATUS_SUCCESS)
    throw std::runtime_error(std::string("MetaX mcDNN Conv2d ") + what + ": " + mcdnnGetErrorString(status));
}
Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &at) {
  if (ctx.device.type() != device || at.groups != 1 ||
      at.stride.size() != 2 || at.padding.size() != 2 || at.dilation.size() != 2)
    return Support::No("mcDNN Conv2d requires 2D geometry and groups=1");
  for (const auto *t : {&a.input, &a.weight, &a.out}) {
    if (t->ndim() != 4 || t->dtype() != DataType::kFloat32 || !t->IsContiguous() ||
        t->device() != ctx.device || !t->numel() || t->numel() > INT_MAX)
      return Support::No("mcDNN Conv2d requires nonempty contiguous FP32 NCHW on its device within int32 geometry");
    for (int i = 0; i < 4; ++i)
      if (t->size(i) <= 0 || t->size(i) > INT_MAX)
        return Support::No("mcDNN Conv2d dimensions must fit positive int32");
  }
  for (int i = 0; i < 2; ++i)
    if (at.stride[i] <= 0 || at.stride[i] > INT_MAX || at.dilation[i] <= 0 || at.dilation[i] > INT_MAX ||
        at.padding[i] < 0 || at.padding[i] > INT_MAX)
      return Support::No("mcDNN Conv2d stride, dilation, or padding out of int32 range");
  if (a.bias) {
#ifndef INFINIOPS_METAX_MCDNN_BIAS
    return Support::No("mcDNN Conv2d bias is disabled");
#else
    // Keep the RGB stem and the small final planes on ordered Convolution.
    const auto ci = a.input.size(1), co = a.out.size(1), side = a.input.size(2);
    if (!ctx.stream || !a.bias->IsContiguous() || a.bias->device() != ctx.device ||
        a.input.size(0) < 16 || a.input.size(0) > 64 ||
        ci < 64 || ci > 512 || ci % 64 || co < 64 || co > 512 || co % 64 ||
        side != a.input.size(3) || (side != 4 && side != 8 && side != 16) ||
        a.out.numel() * ci * 9 < (1u << 24))
      return Support::No("outside dense FP32 mcDNN bias range");
    for (int i = 0; i < 2; ++i)
      if (a.weight.size(i + 2) != 3 || at.stride[i] != 1 ||
          at.dilation[i] != 1 || at.padding[i] != 1)
        return Support::No("mcDNN bias requires same-size 3x3 convolution");
#endif
  }
  int current = -1;
  if (mcGetDevice(&current) != mcSuccess || current != ctx.device.index())
    return Support::No("mcDNN Conv2d requires active tensor device");
  const auto active = metax::current_context();
  if (!metax::is_active_primary<DnnLibrary>(current, active))
    return Support::No("mcDNN Conv2d requires an active runtime primary context");
  if (ctx.stream) {
    mcCtx_t owner{};
    if (mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream), &owner) != mcSuccess || owner != active.context)
      return Support::No("mcDNN Conv2d requires a stream in the active context");
  }
  return Support::Yes();
}
#ifdef INFINIOPS_METAX_MCDNN_BIAS
// The qualified planes have 16, 64 or 256 consecutive elements per channel.
// Read the compact bias directly, including at unaligned tensor offsets.
__global__ void channel_bias(float *out, const float *bias, unsigned count,
                             unsigned channels, unsigned plane_shift) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    out[i] += bias[(i >> plane_shift) % channels];
}
#endif

class Plan final : public sdk::Implementation<Contract> {
  mcdnnTensorDescriptor_t x_{}, y_{};
  mcdnnFilterDescriptor_t w_{};
  mcdnnConvolutionDescriptor_t conv_{};
  mcdnnConvolutionFwdAlgo_t algo_{};
  std::size_t workspace_{};
  const int ordinal_;
  const metax::ContextIdentity owner_;
  void destroy() noexcept {
    if (conv_) mcdnnDestroyConvolutionDescriptor(conv_);
    if (w_) mcdnnDestroyFilterDescriptor(w_);
    if (y_) mcdnnDestroyTensorDescriptor(y_);
    if (x_) mcdnnDestroyTensorDescriptor(x_);
  }
public:
  Plan(const Context &ctx, const Contract::Args &a, const Contract::Attrs &at)
      : ordinal_(ctx.device.index()), owner_(metax::current_context()) {
    try {
      const auto handle = metax::primary_handle<DnnLibrary>(ordinal_, owner_);
      check(mcdnnSetStream(handle, static_cast<mcStream_t>(ctx.stream)), "set stream");
      check(mcdnnCreateTensorDescriptor(&x_), "create input descriptor");
      check(mcdnnCreateTensorDescriptor(&y_), "create output descriptor");
      check(mcdnnCreateFilterDescriptor(&w_), "create weight descriptor");
      check(mcdnnCreateConvolutionDescriptor(&conv_), "create convolution descriptor");
      check(mcdnnSetTensor4dDescriptor(x_, MCDNN_TENSOR_NCHW, MCDNN_DATA_FLOAT,
            int(a.input.size(0)), int(a.input.size(1)), int(a.input.size(2)), int(a.input.size(3))), "input geometry");
      check(mcdnnSetTensor4dDescriptor(y_, MCDNN_TENSOR_NCHW, MCDNN_DATA_FLOAT,
            int(a.out.size(0)), int(a.out.size(1)), int(a.out.size(2)), int(a.out.size(3))), "output geometry");
      check(mcdnnSetFilter4dDescriptor(w_, MCDNN_DATA_FLOAT, MCDNN_TENSOR_NCHW,
            int(a.weight.size(0)), int(a.weight.size(1)), int(a.weight.size(2)), int(a.weight.size(3))), "weight geometry");
      check(mcdnnSetConvolution2dDescriptor(conv_, int(at.padding[0]), int(at.padding[1]),
            int(at.stride[0]), int(at.stride[1]), int(at.dilation[0]), int(at.dilation[1]),
            MCDNN_CROSS_CORRELATION, MCDNN_DATA_FLOAT), "convolution geometry");
      check(mcdnnSetConvolutionMathType(conv_, MCDNN_FMA_MATH), "FP32 math policy");
      mcdnnConvolutionFwdAlgoPerf_t perf[8]{};
      int count = 0;
      const auto selection = mcdnnGetConvolutionForwardAlgorithm_v7(handle, x_, w_, conv_, y_, 8, &count, perf);
      if (selection == MCDNN_STATUS_NOT_SUPPORTED) throw std::invalid_argument("mcDNN Conv2d geometry unsupported");
      check(selection, "algorithm selection");
      int chosen = -1;
      for (int i = 0; i < count && i < 8; ++i) {
        if (perf[i].status == MCDNN_STATUS_NOT_SUPPORTED) continue;
        check(perf[i].status, "algorithm candidate");
        // The SDK's DEFAULT_MATH may truncate FP32 operands. Only the
        // verified deterministic FMA path is eligible for the bias epilogue.
        if (a.bias && (perf[i].mathType != MCDNN_FMA_MATH ||
                       perf[i].algo != MCDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM))
          continue;
        if (perf[i].determinism == MCDNN_DETERMINISTIC) { chosen = i; break; }
      }
      if (chosen < 0) throw std::invalid_argument("mcDNN Conv2d has no supported deterministic forward algorithm");
      algo_ = perf[chosen].algo;
      const auto workspace_status = mcdnnGetConvolutionForwardWorkspaceSize(handle, x_, w_, conv_, y_, algo_, &workspace_);
      if (workspace_status == MCDNN_STATUS_NOT_SUPPORTED) throw std::invalid_argument("mcDNN Conv2d workspace unsupported");
      check(workspace_status, "workspace query");
      if (a.bias && workspace_)
        throw std::invalid_argument("mcDNN biased Conv2d requires zero workspace");
    } catch (...) { destroy(); throw; }
  }
  ~Plan() override { destroy(); }
  std::size_t workspace_size_in_bytes() const override { return workspace_; }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    if (!(metax::current_context() == owner_))
      throw std::runtime_error("mcDNN Conv2d must run in its preparing context");
    if (workspace_ && (!ctx.workspace || ctx.workspace_size_in_bytes < workspace_))
      throw std::invalid_argument("mcDNN Conv2d workspace is insufficient");
    auto stream = static_cast<mcStream_t>(ctx.stream);
    const auto handle = metax::primary_handle<DnnLibrary>(ordinal_, owner_);
    check(mcdnnSetStream(handle, stream), "set execution stream");
    float alpha = 1, beta = 0;
    const auto status = mcdnnConvolutionForward(handle, &alpha, x_, a.input.data(), w_, a.weight.data(),
        conv_, algo_, ctx.workspace, workspace_, &beta, y_, const_cast<void *>(a.out.data()));
    check(status, "forward submission");
    // Conv2d permits bias last. A submission failure must never trigger
    // ordered Convolution after this stream has already written the output.
#ifdef INFINIOPS_METAX_MCDNN_BIAS
    if (a.bias) {
      const unsigned count = static_cast<unsigned>(a.out.numel());
      const unsigned side = static_cast<unsigned>(a.out.size(2));
      constexpr unsigned threads = 256;
      channel_bias<<<(count + threads - 1) / threads, threads, 0, stream>>>(
          static_cast<float *>(const_cast<void *>(a.out.data())),
          static_cast<const float *>(a.bias->data()), count, static_cast<unsigned>(a.out.size(1)),
          side == 4 ? 4 : side == 8 ? 6 : 8);
      if (mcPeekAtLastError() != mcSuccess)
        throw std::runtime_error("MetaX mcDNN Conv2d channel bias launch failed");
    }
#endif
  }
};
struct metax_maca_conv2d_mcdnn final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_conv2d_mcdnn::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.mcdnn.conv2d:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &at) {
      return std::make_unique<Plan>(ctx, a, at);
    }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_conv2d_mcdnn)
