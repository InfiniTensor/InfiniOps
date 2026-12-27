#ifndef INFINI_OPS_BASE_COMPUTE_BLOCK_SPARSE_MQA_LOGITS_H_
#define INFINI_OPS_BASE_COMPUTE_BLOCK_SPARSE_MQA_LOGITS_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// DSA block-sparse MQA logits over the paged indexer cache (SGLang/FlashMLA
// layout).
class ComputeBlockSparseMqaLogits
    : public Operator<ComputeBlockSparseMqaLogits> {
 public:
  ComputeBlockSparseMqaLogits(const Tensor q, const Tensor kv_cache,
                              const Tensor cu_seqlens_q,
                              const Tensor cu_seqlens_kv,
                              const Tensor block_table, const Tensor weights,
                              const int64_t max_q_len, const int64_t max_kv_len,
                              const int64_t max_context_len, Tensor logits)
      : q_metadata_{q},
        kv_cache_metadata_{kv_cache},
        cu_seqlens_q_metadata_{cu_seqlens_q},
        cu_seqlens_kv_metadata_{cu_seqlens_kv},
        block_table_metadata_{block_table},
        weights_metadata_{weights},
        logits_metadata_{logits},
        max_q_len_{max_q_len},
        max_kv_len_{max_kv_len},
        max_context_len_{max_context_len},
        device_index_{q.device().index()} {
    Validate(q, kv_cache, cu_seqlens_q, cu_seqlens_kv, block_table, weights,
             max_q_len, max_kv_len, max_context_len, logits);
  }

  virtual void operator()(const Tensor q, const Tensor kv_cache,
                          const Tensor cu_seqlens_q, const Tensor cu_seqlens_kv,
                          const Tensor block_table, const Tensor weights,
                          const int64_t max_q_len, const int64_t max_kv_len,
                          const int64_t max_context_len,
                          Tensor logits) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor q, const Tensor kv_cache,
                            const Tensor cu_seqlens_q,
                            const Tensor cu_seqlens_kv,
                            const Tensor block_table, const Tensor weights,
                            const int64_t max_q_len, const int64_t max_kv_len,
                            const int64_t max_context_len,
                            Tensor logits) const {
    const std::equal_to<Tensor> same_metadata;
    assert(same_metadata(q_metadata_, q) &&
           same_metadata(kv_cache_metadata_, kv_cache) &&
           same_metadata(cu_seqlens_q_metadata_, cu_seqlens_q) &&
           same_metadata(cu_seqlens_kv_metadata_, cu_seqlens_kv) &&
           same_metadata(block_table_metadata_, block_table) &&
           same_metadata(weights_metadata_, weights) &&
           same_metadata(logits_metadata_, logits) && max_q_len == max_q_len_ &&
           max_kv_len == max_kv_len_ && max_context_len == max_context_len_ &&
           "`ComputeBlockSparseMqaLogits` call metadata must match descriptor");
  }

  int device_index_{0};

  const Tensor q_metadata_;
  const Tensor kv_cache_metadata_;
  const Tensor cu_seqlens_q_metadata_;
  const Tensor cu_seqlens_kv_metadata_;
  const Tensor block_table_metadata_;
  const Tensor weights_metadata_;
  Tensor logits_metadata_;
  const int64_t max_q_len_{};
  const int64_t max_kv_len_{};
  const int64_t max_context_len_{};

 private:
  void Validate(const Tensor q, const Tensor kv_cache,
                const Tensor cu_seqlens_q, const Tensor cu_seqlens_kv,
                const Tensor block_table, const Tensor weights,
                const int64_t max_q_len, const int64_t max_kv_len,
                const int64_t max_context_len, Tensor logits) const {
    assert((kv_cache.device() == q.device() &&
            cu_seqlens_q.device() == q.device() &&
            cu_seqlens_kv.device() == q.device() &&
            block_table.device() == q.device() &&
            weights.device() == q.device() && logits.device() == q.device()) &&
           "`ComputeBlockSparseMqaLogits` requires all tensors on the same "
           "device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_COMPUTE_BLOCK_SPARSE_MQA_LOGITS_H_
