#pragma once

#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "operator.h"

namespace infini::ops {

// cann_ops_transformer 9.3.0.P253, generic_block_sparse_attention (default overload)
// Defaults are resolved by the caller. Tuple outputs use caller-owned storage.
class GenericBlockSparseAttention : public Operator<GenericBlockSparseAttention> {
 public:
  GenericBlockSparseAttention(const Tensor q,
                              const Tensor k,
                              const Tensor v,
                              const Tensor sparse_block_idx,
                              const Tensor sparse_block_count,
                              const std::vector<int64_t> block_shape,
                              const std::optional<Tensor> metadata,
                              const std::optional<Tensor> attn_mask,
                              const std::optional<Tensor> q_dequant_scale,
                              const std::optional<Tensor> k_dequant_scale,
                              const std::optional<Tensor> v_dequant_scale,
                              const std::optional<Tensor> p_quant_scale,
                              const std::optional<Tensor> cu_seqlens_q,
                              const std::optional<Tensor> cu_seqlens_kv,
                              const std::optional<Tensor> seqused_q,
                              const std::optional<Tensor> seqused_kv,
                              const std::optional<Tensor> block_table,
                              const std::string layout_q,
                              const std::string layout_kv,
                              const int64_t layout_sparse_pattern,
                              const double softmax_scale,
                              const int64_t mask_mode,
                              const int64_t quant_mode,
                              const double dst_type_max,
                              const int64_t softmax_precision,
                              const int64_t win_left,
                              const int64_t win_right,
                              const bool return_softmax_lse,
                              const int64_t residual_block_mode,
                              const bool is_consistent_topk,
                              const std::optional<DataType> attention_out_dtype,
                              Tensor attention_out,
                              Tensor softmax_lse) {
    if (block_shape.size() != 2 || block_shape[0] <= 0 || block_shape[1] <= 0)
      throw std::invalid_argument("expected two positive block dimensions");
    if ((attention_out_dtype && *attention_out_dtype != attention_out.dtype()) ||
        (!attention_out_dtype && (quant_mode != 0 || attention_out.dtype() != q.dtype())) ||
        softmax_lse.dtype() != DataType::kFloat32 ||
        return_softmax_lse != (softmax_lse.numel() != 0))
      throw std::invalid_argument("invalid sparse attention outputs");
  }

  virtual void operator()(const Tensor q,
                          const Tensor k,
                          const Tensor v,
                          const Tensor sparse_block_idx,
                          const Tensor sparse_block_count,
                          const std::vector<int64_t> block_shape,
                          const std::optional<Tensor> metadata,
                          const std::optional<Tensor> attn_mask,
                          const std::optional<Tensor> q_dequant_scale,
                          const std::optional<Tensor> k_dequant_scale,
                          const std::optional<Tensor> v_dequant_scale,
                          const std::optional<Tensor> p_quant_scale,
                          const std::optional<Tensor> cu_seqlens_q,
                          const std::optional<Tensor> cu_seqlens_kv,
                          const std::optional<Tensor> seqused_q,
                          const std::optional<Tensor> seqused_kv,
                          const std::optional<Tensor> block_table,
                          const std::string layout_q,
                          const std::string layout_kv,
                          const int64_t layout_sparse_pattern,
                          const double softmax_scale,
                          const int64_t mask_mode,
                          const int64_t quant_mode,
                          const double dst_type_max,
                          const int64_t softmax_precision,
                          const int64_t win_left,
                          const int64_t win_right,
                          const bool return_softmax_lse,
                          const int64_t residual_block_mode,
                          const bool is_consistent_topk,
                          const std::optional<DataType> attention_out_dtype,
                          Tensor attention_out,
                          Tensor softmax_lse) const = 0;
};

}  // namespace infini::ops
