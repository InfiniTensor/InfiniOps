#include "lse.h"
#include <infini/ops/contracts/flash_attn_varlen_backward.h>
#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include "../common/runtime.h"
#include "../common/workspace.h"
#include <cnnl_extra.h>

#include <cmath>
#include <limits>
#include <string>

namespace {
using namespace infini::ops;
using Forward = contracts::FlashAttnVarlenFunc;
using Backward = contracts::FlashAttnVarlenBackward;
namespace vendor = cambricon::cnnl;
constexpr auto device = Device::Type::kCambricon;

void check(cnnlStatus_t status, const char *what) {
  if (status != CNNL_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + ": " + std::to_string(status));
}

struct DestroyFlash {
  void operator()(cnnlFlashAttentionDescriptor_t p) const noexcept {
    (void)cnnlDestroyFlashAttentionDescriptor(p);
  }
};

template<class C, bool batched = false> class Packed final : public sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static constexpr bool forward = std::is_same_v<C, Forward>;

  static float scale(const Args &a, const Attrs &v) {
    return static_cast<float>(v.softmax_scale.value_or(1.0 / std::sqrt(double(a.q.size(2)))));
  }

public:
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if constexpr (forward) {
      if (a.block_table || a.alibi_slopes)
        return Support::No("packed CNNL attention excludes paging and bias");
    }
    const auto n = a.q.size(0);
    if constexpr (batched) {
      static_assert(!forward);
      // Valid device prefixes with total == batch * maximum imply equal
      // lengths. Require the public [H,T] LSE and [T,H,D] saved output.
      const auto offsets = a.cu_seqlens_q.size(0);
      const auto length = v.max_seqlen_q;
      if (offsets != a.cu_seqlens_k.size(0) || length != v.max_seqlen_k ||
          !((offsets == 3 && (length == 4096 || length == 2049)) ||
            (offsets == 5 && length == 1024)) ||
          n != (offsets - 1) * std::size_t(length) ||
          scale(a, v) != static_cast<float>(1.0 / std::sqrt(72.0)))
        return Support::No("requires a qualified equal-length batch and default scale");
    } else if (a.cu_seqlens_q.size(0) != 2 || n > 4097 ||
               v.max_seqlen_q != std::int64_t(n) || v.max_seqlen_k != std::int64_t(n)) {
      return Support::No("requires a single sequence with exact bounds");
    }
    if (v.causal || v.window_size[0] != -1 || v.window_size[1] != -1 ||
        a.q.dtype() != DataType::kBFloat16 || a.q.size(1) != 16 || a.q.size(2) != 72 ||
        a.q.shape() != a.k.shape() || a.q.numel() <= (1u << 22) ||
        (v.softmax_scale && (!(*v.softmax_scale > 0.0 && *v.softmax_scale <= 1.0) ||
                             static_cast<float>(*v.softmax_scale) == 0.f)))
      return Support::No("requires long unmasked packed BF16 self attention with 16 heads of width 72");
    bool dense = true;
    C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      dense = dense && t.device() == ctx.device && t.IsContiguous();
    });
    int current = -1;
    if (!dense || ctx.device.type() != device || !ctx.stream ||
        cnrtGetDevice(&current) != cnrtSuccess || current != int(ctx.device.index()))
      return Support::No("requires dense tensors and explicit stream on the current MLU");
    return Support::Yes();
  }

  Packed(const Args &a, const Attrs &v) : handle_(vendor::create_handle<true>()) {
    // Every activation and its gradient have identical [T,H,D] metadata.
    // CNNL consumes both prefixes and emits [H,T] LSE directly.
    const std::int64_t n = a.q.size(0), h = a.q.size(1), d = a.q.size(2);
    const std::int64_t shape[] = {n, h, d}, strides[] = {h * d, d, 1};
    const std::int64_t lse_shape[] = {h, n}, lse_strides[] = {n, 1};
    const std::int64_t offsets = batched ? a.cu_seqlens_q.size(0) : 2, one = 1;
    x_ = vendor::create_descriptor<true>(a.q.dtype(), 3, shape, strides);
    cu_ = vendor::create_descriptor<true>(DataType::kInt32, 1, &offsets, &one);
    lse_ = vendor::create_descriptor<true>(DataType::kFloat32, 2, lse_shape, lse_strides);
    cnnlFlashAttentionDescriptor_t raw = nullptr;
    check(cnnlCreateFlashAttentionDescriptor(&raw), "cnnlCreateFlashAttentionDescriptor");
    flash_.reset(raw);
    const auto x = x_.get(), cu = cu_.get();
    bool need_scratch = true;
    if constexpr (forward) {
      check(cnnlSetFlashAttentionDescriptor_v2(raw, CNNL_DTYPE_FLOAT,
          CNNL_COMPUTATION_HIGH_PRECISION, CNNL_ATTN_MASK_NONE, CNNL_ATTN_TENSOR_LAYOUT_PACKED,
          true, false, false, n, n, 0.f, scale(a, v)), "cnnlSetFlashAttentionDescriptor_v2");
      check(cnnlGetFlashAttentionForwardWorkspaceSize_v3(handle_.get(), raw, x, x, x,
          cu, cu, nullptr, nullptr, nullptr, lse_.get(), x, &bytes_),
          "cnnlGetFlashAttentionForwardWorkspaceSize_v3");
      need_scratch = !a.softmax_lse;
    } else {
      check(cnnlSetFlashAttentionBackwardDescriptor_v2(raw, CNNL_DTYPE_FLOAT,
          CNNL_COMPUTATION_HIGH_PRECISION, CNNL_ATTN_MASK_NONE, CNNL_ATTN_TENSOR_LAYOUT_PACKED,
          true, false, false, v.max_seqlen_q, v.max_seqlen_k, 0.f, scale(a, v)),
          "cnnlSetFlashAttentionBackwardDescriptor_v2");
      check(cnnlGetFlashAttentionBackwardWorkspaceSize_v3(handle_.get(), raw, x, x, x, cu,
          x, x, x, x, x, nullptr, nullptr, &bytes_), "cnnlGetFlashAttentionBackwardWorkspaceSize_v3");
    }
    if (need_scratch) {
      scratch_lse_ = n * h * sizeof(float);
      if (bytes_ > std::numeric_limits<std::size_t>::max() - scratch_lse_ - 255)
        throw std::overflow_error("packed attention workspace overflow");
      lse_offset_ = (bytes_ + 255) / 256 * 256;
    }
  }

  std::size_t workspace_size_in_bytes() const override {
    return scratch_lse_ ? lse_offset_ + scratch_lse_ : bytes_;
  }
  bool capture_safe() const override { return false; }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto x = x_.get(), cu = cu_.get();
    auto output = [](const Tensor &t) { return const_cast<void *>(t.data()); };
    std::size_t rng[2] = {};
    check(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)), "cnnlSetQueue");
    if constexpr (forward) {
      vendor::check_workspace(ctx, workspace_size_in_bytes(), {&a.q, &a.k, &a.v,
          &a.cu_seqlens_q, &a.cu_seqlens_k, &a.out, a.softmax_lse ? &*a.softmax_lse : nullptr});
      void *saved = a.softmax_lse ? output(*a.softmax_lse)
                                  : static_cast<char *>(ctx.workspace) + lse_offset_;
      check(cnnlFlashAttentionForward_v2(handle_.get(), flash_.get(), x, a.q.data(),
          x, a.k.data(), x, a.v.data(), cu, a.cu_seqlens_q.data(), cu, a.cu_seqlens_k.data(),
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, rng, ctx.workspace, bytes_,
          nullptr, nullptr, lse_.get(), saved, x, output(a.out)), "cnnlFlashAttentionForward_v2");
      if (a.softmax_lse)
        cambricon::finish_packed_lse(static_cast<cnrtQueue_t>(ctx.stream), a.q.data(), a.k.data(),
                                    saved, int(a.q.size(0)));
    } else {
      vendor::check_workspace(ctx, workspace_size_in_bytes(), {&a.q, &a.k, &a.v, &a.cu_seqlens_q, &a.cu_seqlens_k,
          &a.out, &a.softmax_lse, &a.grad_out, &a.dq, &a.dk, &a.dv});
      auto *saved = static_cast<char *>(ctx.workspace) + lse_offset_;
      cambricon::prepare_packed_lse(static_cast<cnrtQueue_t>(ctx.stream), a.softmax_lse.data(),
                                   saved, int(a.q.size(0)));
      check(cnnlFlashAttentionBackward_v2(handle_.get(), flash_.get(), x, a.grad_out.data(),
          x, a.q.data(), x, a.k.data(), x, a.v.data(), x, a.out.data(), lse_.get(),
          saved, cu, a.cu_seqlens_q.data(), cu, a.cu_seqlens_k.data(),
          nullptr, nullptr, nullptr, nullptr, rng, ctx.workspace, bytes_, x, output(a.dq),
          x, output(a.dk), x, output(a.dv), nullptr, nullptr, nullptr, nullptr),
          "cnnlFlashAttentionBackward_v2");
    }
  }

private:
  vendor::Handle handle_;
  vendor::Descriptor x_, cu_, lse_;
  std::unique_ptr<std::remove_pointer_t<cnnlFlashAttentionDescriptor_t>, DestroyFlash> flash_;
  std::size_t bytes_ = 0, lse_offset_ = 0, scratch_lse_ = 0;
};

template<class C> void extend(sdk::Registry &r, const char *name) {
  r.add_domain<C>({std::string(name) + C::hash, C::hash, Packed<C>::supports,
    [](const Context &, const typename C::Args &a, const typename C::Attrs &v) {
      return std::make_unique<Packed<C>>(a, v);
    }, device});
}

struct cambricon_cnnl_flash_attn_packed final {
  static void publish(sdk::Registry &);
};

void cambricon_cnnl_flash_attn_packed::publish(sdk::Registry &r) {
  extend<Forward>(r, "cambricon.cnnl.flash_attn_packed:");
  extend<Backward>(r, "cambricon.cnnl.flash_attn_packed_backward:");
#ifdef INFINIOPS_CAMBRICON_BATCHED_PACKED_BACKWARD
  using Batch = Packed<Backward, true>;
  r.add_variant<Backward>({"cambricon.cnnl.flash_attn_packed_backward.batched",
    Backward::hash, Batch::supports,
    [](const Context &, const Backward::Args &a, const Backward::Attrs &v) {
      return std::make_unique<Batch>(a, v);
    }, device});
#endif
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_flash_attn_packed)
