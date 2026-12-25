#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include "../common/runtime.h"
#include <cnnl_extra.h>

#include <cmath>
#include <limits>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::FlashAttnVarlenFunc;
namespace cnnl = infini::ops::cambricon::cnnl;
constexpr auto device = Device::Type::kCambricon;

void check(cnnlStatus_t status, const char *message) {
  cnnl::check<true>(status == CNNL_STATUS_SUCCESS, message);
}

cnnl::Descriptor descriptor(const Tensor &tensor) {
  std::vector<std::int64_t> shape(tensor.shape().begin(), tensor.shape().end());
  std::vector<std::int64_t> strides(tensor.strides().begin(), tensor.strides().end());
  return cnnl::create_descriptor<true>(tensor.dtype(), int(shape.size()), shape.data(), strides.data());
}

struct FlashDeleter {
  void operator()(cnnlFlashAttentionDescriptor_t descriptor) const noexcept {
    if (descriptor) (void)cnnlDestroyFlashAttentionDescriptor(descriptor);
  }
};
using Flash = std::unique_ptr<std::remove_pointer_t<cnnlFlashAttentionDescriptor_t>, FlashDeleter>;

Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  if (ctx.device.type() != device || !ctx.stream || a.block_table || a.alibi_slopes || a.softmax_lse ||
      !attrs.causal || attrs.window_size != std::vector<int64_t>{-1, -1} ||
      attrs.max_seqlen_q <= 0 || attrs.max_seqlen_k <= 0 ||
      attrs.max_seqlen_q > INT32_MAX || attrs.max_seqlen_k > INT32_MAX ||
      (attrs.softmax_scale && !std::isfinite(*attrs.softmax_scale)))
    return Support::No("Cambricon packed attention requires causal inference and explicit stream");
  if (a.q.dtype() != DataType::kFloat16 && a.q.dtype() != DataType::kBFloat16)
    return Support::No("Cambricon packed attention requires FP16 or BF16");
  for (const auto *tensor : {&a.q, &a.k, &a.v, &a.out, &a.cu_seqlens_q, &a.cu_seqlens_k}) {
    if (tensor->stride(-1) != 1) return Support::No("Cambricon packed attention requires unit last stride");
    for (std::size_t i = 0; i < tensor->ndim(); ++i)
      if (tensor->size(i) > INT32_MAX || tensor->stride(i) > INT32_MAX)
        return Support::No("Cambricon attention tensor exceeds CNNL descriptor limits");
  }
  if (!a.cu_seqlens_q.IsContiguous() || !a.cu_seqlens_k.IsContiguous() || !a.out.IsContiguous())
    return Support::No("Cambricon attention requires contiguous prefix arrays and output");
  if (a.q.size(0) && a.q.size(1) > std::numeric_limits<std::size_t>::max() / a.q.size(0) / sizeof(float))
    return Support::No("Cambricon attention LSE size overflow");
  return Support::Yes();
}

class Attention final : public sdk::Implementation<Contract> {
public:
  Attention(const Contract::Args &a, const Contract::Attrs &attrs)
      : handle_(cnnl::create_handle<true>()), q_(descriptor(a.q)), k_(descriptor(a.k)),
        v_(descriptor(a.v)), cuq_(descriptor(a.cu_seqlens_q)), cuk_(descriptor(a.cu_seqlens_k)),
        out_(descriptor(a.out)) {
    cnnlFlashAttentionDescriptor_t raw = nullptr;
    check(cnnlCreateFlashAttentionDescriptor(&raw), "cnnlCreateFlashAttentionDescriptor");
    flash_.reset(raw);
    const float scale = float(attrs.softmax_scale.value_or(1.0 / std::sqrt(double(a.q.size(2)))));
    check(cnnlSetFlashAttentionDescriptor_v2(flash_.get(), CNNL_DTYPE_FLOAT,
          CNNL_COMPUTATION_HIGH_PRECISION, CNNL_ATTN_MASK_CAUSAL,
          CNNL_ATTN_TENSOR_LAYOUT_PACKED, true, false, false,
          int(attrs.max_seqlen_q), int(attrs.max_seqlen_k), 0, scale), "cnnlSetFlashAttentionDescriptor_v2");
    const std::int64_t shape[] = {std::int64_t(a.q.size(1)), std::int64_t(a.q.size(0))};
    const std::int64_t strides[] = {shape[1], 1};
    lse_ = cnnl::create_descriptor<true>(DataType::kFloat32, 2, shape, strides);
    lse_bytes_ = a.q.size(0) * a.q.size(1) * sizeof(float);
    check(cnnlGetFlashAttentionForwardWorkspaceSize_v3(handle_.get(), flash_.get(), q_.get(), k_.get(),
          v_.get(), cuq_.get(), cuk_.get(), nullptr, nullptr, nullptr, lse_.get(), out_.get(), &bytes_),
          "cnnlGetFlashAttentionForwardWorkspaceSize_v3");
    if (lse_bytes_ > std::numeric_limits<std::size_t>::max() - 255 ||
        bytes_ > std::numeric_limits<std::size_t>::max() - lse_bytes_ - 255)
      throw std::overflow_error("Cambricon attention workspace overflow");
    lse_offset_ = (bytes_ + 255) / 256 * 256;
  }
  std::size_t workspace_size_in_bytes() const override { return lse_offset_ + lse_bytes_; }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    check(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)), "cnnlSetQueue");
    size_t rng[2] = {0, 0};
    auto *lse = static_cast<char *>(ctx.workspace) + lse_offset_;
    check(cnnlFlashAttentionForward_v2(handle_.get(), flash_.get(), q_.get(), a.q.data(),
          k_.get(), a.k.data(), v_.get(), a.v.data(), cuq_.get(), a.cu_seqlens_q.data(),
          cuk_.get(), a.cu_seqlens_k.data(), nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, rng, ctx.workspace, bytes_, nullptr, nullptr, lse_.get(), lse,
          out_.get(), const_cast<void *>(a.out.data())), "cnnlFlashAttentionForward_v2");
  }
private:
  cnnl::Handle handle_;
  cnnl::Descriptor q_, k_, v_, cuq_, cuk_, out_, lse_;
  Flash flash_;
  std::size_t bytes_ = 0, lse_bytes_ = 0, lse_offset_ = 0;
};

struct cambricon_cnnl_flash_attn_varlen final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_flash_attn_varlen::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.flash_attn_varlen:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
    [](const Context &, const Contract::Args &a, const Contract::Attrs &attrs) {
      return std::make_unique<Attention>(a, attrs);
    }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_flash_attn_varlen)
