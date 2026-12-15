#ifndef INFINI_OPS_BASE_SELECT_PREFILL_TOPK_BLOCK_INDICES_H_
#define INFINI_OPS_BASE_SELECT_PREFILL_TOPK_BLOCK_INDICES_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// DSA prefill: select the top-k KV blocks per query block from block-sparse
// logits.
class SelectPrefillTopkBlockIndices
    : public Operator<SelectPrefillTopkBlockIndices> {
 public:
  SelectPrefillTopkBlockIndices(const Tensor logits, const Tensor cu_seqlen_ks,
                                const Tensor cu_seqlen_ke, Tensor topk_indices)
      : logits_metadata_{logits},
        cu_seqlen_ks_metadata_{cu_seqlen_ks},
        cu_seqlen_ke_metadata_{cu_seqlen_ke},
        topk_indices_metadata_{topk_indices},
        device_index_{logits.device().index()} {
    Validate(logits, cu_seqlen_ks, cu_seqlen_ke, topk_indices);
  }

  virtual void operator()(const Tensor logits, const Tensor cu_seqlen_ks,
                          const Tensor cu_seqlen_ke,
                          Tensor topk_indices) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor logits, const Tensor cu_seqlen_ks,
                            const Tensor cu_seqlen_ke,
                            Tensor topk_indices) const {
    const std::equal_to<Tensor> same_metadata;
    assert(
        same_metadata(logits_metadata_, logits) &&
        same_metadata(cu_seqlen_ks_metadata_, cu_seqlen_ks) &&
        same_metadata(cu_seqlen_ke_metadata_, cu_seqlen_ke) &&
        same_metadata(topk_indices_metadata_, topk_indices) &&
        "`SelectPrefillTopkBlockIndices` call metadata must match descriptor");
  }

  int device_index_{0};

  const Tensor logits_metadata_;
  const Tensor cu_seqlen_ks_metadata_;
  const Tensor cu_seqlen_ke_metadata_;
  Tensor topk_indices_metadata_;

 private:
  void Validate(const Tensor logits, const Tensor cu_seqlen_ks,
                const Tensor cu_seqlen_ke, Tensor topk_indices) const {
    assert((cu_seqlen_ks.device() == logits.device() &&
            cu_seqlen_ke.device() == logits.device() &&
            topk_indices.device() == logits.device()) &&
           "`SelectPrefillTopkBlockIndices` requires all tensors on the same "
           "device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_SELECT_PREFILL_TOPK_BLOCK_INDICES_H_
