#pragma once

#include "aclnnop/aclnn_generic_block_sparse_attention_metadata.h"
#include "base/generic_block_sparse_attention_metadata.h"
#include "native/ascend/elementwise_aclnn_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"

namespace infini::ops {

template <>
class Operator<GenericBlockSparseAttentionMetadata, Device::Type::kAscend>
    : public GenericBlockSparseAttentionMetadata {
 public:
  using GenericBlockSparseAttentionMetadata::GenericBlockSparseAttentionMetadata;
  bool capture_safe() const override { return false; }

  void operator()(const Tensor sparse_block_idx,
                  const Tensor sparse_block_count,
                  const int64_t num_heads_q,
                  const int64_t num_heads_kv,
                  const int64_t head_dim,
                  const std::vector<int64_t> block_shape,
                  const std::optional<Tensor> cu_seqlens_q,
                  const std::optional<Tensor> cu_seqlens_kv,
                  const std::optional<Tensor> seqused_q,
                  const std::optional<Tensor> seqused_kv,
                  const int64_t max_seqlen_q,
                  const int64_t max_seqlen_kv,
                  const std::string layout_q,
                  const std::string layout_kv,
                  const int64_t layout_sparse_pattern,
                  const int64_t mask_mode,
                  const int64_t quant_mode,
                  const int64_t softmax_precision,
                  const int64_t win_left,
                  const int64_t win_right,
                  const int64_t residual_block_mode,
                  const bool is_consistent_topk,
                  Tensor metadata) const override {
    using namespace ascend::elementwise;
    ascend::qwen4::AclIntArrayGuard sizes(aclCreateIntArray(
        block_shape.data(), block_shape.size()));
    Run(static_cast<aclrtStream>(stream_), "aclnnGenericBlockSparseAttentionMetadata",
        aclnnGenericBlockSparseAttentionMetadataGetWorkspaceSize, aclnnGenericBlockSparseAttentionMetadata,
        View(sparse_block_idx),
        View(sparse_block_count),
        View(cu_seqlens_q),
        View(cu_seqlens_kv),
        View(seqused_q),
        View(seqused_kv),
        max_seqlen_q,
        max_seqlen_kv,
        num_heads_q,
        num_heads_kv,
        head_dim,
        sizes.ptr,
        const_cast<char*>(layout_q.c_str()),
        const_cast<char*>(layout_kv.c_str()),
        layout_sparse_pattern,
        mask_mode,
        quant_mode,
        softmax_precision,
        win_left,
        win_right,
        residual_block_mode,
        is_consistent_topk,
        View(metadata));
  }
};

}  // namespace infini::ops
