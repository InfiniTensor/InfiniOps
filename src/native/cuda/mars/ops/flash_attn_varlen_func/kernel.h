#ifndef INFINI_OPS_MARS_FLASH_ATTN_VARLEN_FUNC_KERNEL_H_
#define INFINI_OPS_MARS_FLASH_ATTN_VARLEN_FUNC_KERNEL_H_

#include <optional>
#include <vector>

#include "base/flash_attn_varlen_func.h"
#include "native/cuda/mars/ops/flash_attn_common.h"

namespace infini::ops {

template <>
class Operator<FlashAttnVarlenFunc, Device::Type::kMars, 0>
    : public FlashAttnVarlenFunc {
 public:
  Operator(const Tensor q, const Tensor k, const Tensor v,
           const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
           const std::optional<Tensor> alibi_slopes,
           const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
           const int64_t max_seqlen_k, const double dropout_p,
           const std::optional<double> softmax_scale, const bool causal,
           const std::vector<int64_t> window_size, const double softcap,
           const bool deterministic, const bool return_attn_probs, Tensor out,
           std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask)
      : FlashAttnVarlenFunc(q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes,
                            block_table, max_seqlen_q, max_seqlen_k, dropout_p,
                            softmax_scale, causal, window_size, softcap,
                            deterministic, return_attn_probs, out, softmax_lse,
                            s_dmask),
        max_seqlen_q_(max_seqlen_q),
        max_seqlen_k_(max_seqlen_k),
        lse_bytes_(static_cast<std::size_t>(cu_seqlens_q.numel() - 1) *
                   q.size(1) * max_seqlen_q * sizeof(float)) {}

  std::size_t workspace_size_in_bytes() const override { return lse_bytes_; }

  static bool supports(
      const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q,
      const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,
      const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
      const int64_t max_seqlen_k, const double dropout_p,
      const std::optional<double> softmax_scale, const bool causal,
      const std::vector<int64_t> window_size, const double softcap,
      const bool deterministic, const bool return_attn_probs, Tensor out,
      std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask) {
    using namespace mars_flash_attn;
    return FlashAttnVarlenFunc::supports(
               q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,
               max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
               window_size, softcap, deterministic, return_attn_probs, out,
               softmax_lse, s_dmask) &&
           block_table && !alibi_slopes && !return_attn_probs && !softmax_lse &&
           !s_dmask && k.shape() == v.shape() && max_seqlen_q <= INT_MAX &&
           max_seqlen_k <= INT_MAX && q.size(2) <= 256 && FitsDescriptor(q) && FitsDescriptor(k) &&
           FitsDescriptor(v) && FitsDescriptor(cu_seqlens_q) &&
           FitsDescriptor(cu_seqlens_k) &&
           q.size(1) <= INT_MAX / max_seqlen_q && FitsDescriptor(out) &&
           FitsDescriptor(*block_table) && max_seqlen_q <= q.size(0) &&
           k.size(1) > 0 && block_table->size(1) <= INT_MAX / k.size(1) &&
           max_seqlen_k <= block_table->size(1) * k.size(1) &&
           ValidScale(softmax_scale) && window_size[0] <= INT_MAX &&
           window_size[1] <= INT_MAX;
  }

  // The short form has no page table.
  static bool supports(const Tensor, const Tensor, const Tensor, const Tensor,
                       const Tensor, int64_t, int64_t, Tensor) {
    return false;
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor cu_seqlens_q, const Tensor cu_seqlens_k,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<Tensor> block_table,
                  const int64_t max_seqlen_q, const int64_t max_seqlen_k,
                  const double dropout_p,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool deterministic, const bool return_attn_probs,
                  Tensor out, std::optional<Tensor> softmax_lse,
                  std::optional<Tensor> s_dmask) const override;

 private:
  int64_t max_seqlen_q_;
  int64_t max_seqlen_k_;
  std::size_t lse_bytes_;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_FLASH_ATTN_VARLEN_FUNC_KERNEL_H_
