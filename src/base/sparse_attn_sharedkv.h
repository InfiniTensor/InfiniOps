#ifndef INFINI_OPS_BASE_SPARSE_ATTN_SHAREDKV_H_
#define INFINI_OPS_BASE_SPARSE_ATTN_SHAREDKV_H_

#include <cstdint>
#include <optional>
#include <string>

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class SparseAttnSharedkv : public Operator<SparseAttnSharedkv> {
 public:
  static constexpr bool kAutomaticDefault = true;

  SparseAttnSharedkv(const Tensor q, const std::optional<Tensor> ori_kv,
                     const std::optional<Tensor> cmp_kv,
                     const std::optional<Tensor> ori_sparse_indices,
                     const std::optional<Tensor> cmp_sparse_indices,
                     const std::optional<Tensor> ori_block_table,
                     const std::optional<Tensor> cmp_block_table,
                     const std::optional<Tensor> cu_seqlens_q,
                     const std::optional<Tensor> cu_seqlens_ori_kv,
                     const std::optional<Tensor> cu_seqlens_cmp_kv,
                     const std::optional<Tensor> seqused_q,
                     const std::optional<Tensor> seqused_kv,
                     const std::optional<Tensor> sinks,
                     const std::optional<Tensor> metadata, double softmax_scale,
                     int64_t cmp_ratio, int64_t ori_mask_mode,
                     int64_t cmp_mask_mode, int64_t ori_kv_stride,
                     int64_t cmp_kv_stride, int64_t ori_win_left,
                     int64_t ori_win_right, std::string layout_q,
                     std::string layout_kv, bool return_softmax_lse,
                     Tensor output, std::optional<Tensor> softmax_lse) {}

  virtual void operator()(const Tensor q, const std::optional<Tensor> ori_kv,
                          const std::optional<Tensor> cmp_kv,
                          const std::optional<Tensor> ori_sparse_indices,
                          const std::optional<Tensor> cmp_sparse_indices,
                          const std::optional<Tensor> ori_block_table,
                          const std::optional<Tensor> cmp_block_table,
                          const std::optional<Tensor> cu_seqlens_q,
                          const std::optional<Tensor> cu_seqlens_ori_kv,
                          const std::optional<Tensor> cu_seqlens_cmp_kv,
                          const std::optional<Tensor> seqused_q,
                          const std::optional<Tensor> seqused_kv,
                          const std::optional<Tensor> sinks,
                          const std::optional<Tensor> metadata,
                          double softmax_scale, int64_t cmp_ratio,
                          int64_t ori_mask_mode, int64_t cmp_mask_mode,
                          int64_t ori_kv_stride, int64_t cmp_kv_stride,
                          int64_t ori_win_left, int64_t ori_win_right,
                          std::string layout_q, std::string layout_kv,
                          bool return_softmax_lse, Tensor output,
                          std::optional<Tensor> softmax_lse) const = 0;
};

}  // namespace infini::ops

#endif
