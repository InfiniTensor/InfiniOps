#ifndef INFINI_OPS_BASE_SELECT_DECODE_TOPK_BLOCK_INDICES_H_
#define INFINI_OPS_BASE_SELECT_DECODE_TOPK_BLOCK_INDICES_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// DSA decode: select the top-k KV blocks per request from block-sparse logits.
class SelectDecodeTopkBlockIndices
    : public Operator<SelectDecodeTopkBlockIndices> {
 public:
  SelectDecodeTopkBlockIndices(const Tensor logits, const Tensor seq_lens,
                               Tensor topk_indices)
      : logits_metadata_{logits},
        seq_lens_metadata_{seq_lens},
        topk_indices_metadata_{topk_indices},
        device_index_{logits.device().index()} {
    Validate(logits, seq_lens, topk_indices);
  }

  virtual void operator()(const Tensor logits, const Tensor seq_lens,
                          Tensor topk_indices) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor logits, const Tensor seq_lens,
                            Tensor topk_indices) const {
    const std::equal_to<Tensor> same_metadata;
    assert(
        same_metadata(logits_metadata_, logits) &&
        same_metadata(seq_lens_metadata_, seq_lens) &&
        same_metadata(topk_indices_metadata_, topk_indices) &&
        "`SelectDecodeTopkBlockIndices` call metadata must match descriptor");
  }

  int device_index_{0};

  const Tensor logits_metadata_;
  const Tensor seq_lens_metadata_;
  Tensor topk_indices_metadata_;

 private:
  void Validate(const Tensor logits, const Tensor seq_lens,
                Tensor topk_indices) const {
    assert((seq_lens.device() == logits.device() &&
            topk_indices.device() == logits.device()) &&
           "`SelectDecodeTopkBlockIndices` requires all tensors on the same "
           "device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_SELECT_DECODE_TOPK_BLOCK_INDICES_H_
