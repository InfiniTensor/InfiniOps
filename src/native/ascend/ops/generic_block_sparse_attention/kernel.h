#pragma once

#include "aclnnop/aclnn_generic_block_sparse_attention.h"
#include "base/generic_block_sparse_attention.h"
#include "native/ascend/elementwise_aclnn_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"

namespace infini::ops {

template <>
class Operator<GenericBlockSparseAttention, Device::Type::kAscend>
    : public GenericBlockSparseAttention {
 public:
  using GenericBlockSparseAttention::GenericBlockSparseAttention;
  bool capture_safe() const override { return false; }

  void operator()(const Tensor q,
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
                  Tensor softmax_lse) const override {
    using namespace ascend::elementwise;
    ascend::qwen4::AclIntArrayGuard sizes(aclCreateIntArray(
        block_shape.data(), block_shape.size()));
    Run(static_cast<aclrtStream>(stream_), "aclnnGenericBlockSparseAttention",
        aclnnGenericBlockSparseAttentionGetWorkspaceSize, aclnnGenericBlockSparseAttention,
        View(q),
        View(k),
        View(v),
        View(sparse_block_idx),
        View(sparse_block_count),
        View(metadata),
        View(attn_mask),
        View(q_dequant_scale),
        View(k_dequant_scale),
        View(v_dequant_scale),
        View(p_quant_scale),
        View(cu_seqlens_q),
        View(cu_seqlens_kv),
        View(seqused_q),
        View(seqused_kv),
        View(block_table),
        sizes.ptr,
        const_cast<char*>(layout_q.c_str()),
        const_cast<char*>(layout_kv.c_str()),
        layout_sparse_pattern,
        softmax_scale,
        mask_mode,
        quant_mode,
        dst_type_max,
        softmax_precision,
        win_left,
        win_right,
        return_softmax_lse,
        residual_block_mode,
        is_consistent_topk,
        View(attention_out),
        View(softmax_lse));
  }
};

}  // namespace infini::ops
