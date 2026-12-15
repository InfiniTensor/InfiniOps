#ifndef INFINI_OPS_BASE_TOPK_INDICES_CONTEXT_LENS_H_
#define INFINI_OPS_BASE_TOPK_INDICES_CONTEXT_LENS_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// Count the valid (non-negative) selected KV blocks per query row.
class TopkIndicesContextLens : public Operator<TopkIndicesContextLens> {
 public:
  TopkIndicesContextLens(const Tensor indices, Tensor topk_lens)
      : indices_metadata_{indices},
        topk_lens_metadata_{topk_lens},
        device_index_{indices.device().index()} {
    Validate(indices, topk_lens);
  }

  virtual void operator()(const Tensor indices, Tensor topk_lens) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor indices, Tensor topk_lens) const {
    const std::equal_to<Tensor> same_metadata;
    assert(same_metadata(indices_metadata_, indices) &&
           same_metadata(topk_lens_metadata_, topk_lens) &&
           "`TopkIndicesContextLens` call metadata must match descriptor");
  }

  int device_index_{0};

  const Tensor indices_metadata_;
  Tensor topk_lens_metadata_;

 private:
  void Validate(const Tensor indices, Tensor topk_lens) const {
    assert((topk_lens.device() == indices.device()) &&
           "`TopkIndicesContextLens` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_TOPK_INDICES_CONTEXT_LENS_H_
