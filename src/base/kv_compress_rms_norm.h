#ifndef INFINI_OPS_BASE_KV_COMPRESS_RMS_NORM_H_
#define INFINI_OPS_BASE_KV_COMPRESS_RMS_NORM_H_

#include "operator.h"

namespace infini::ops {

// Pool block latents with channel-wise softmax over the token dimension, then
// apply weighted RMS normalization. A two-head-width input includes an
// overlapping contribution from the previous block.
class KvCompressRmsNorm : public Operator<KvCompressRmsNorm> {
 public:
  KvCompressRmsNorm(const Tensor kv, const Tensor scores, const Tensor ape,
                    const Tensor norm_weight, int64_t ratio, double epsilon,
                    Tensor out) {}

  virtual void operator()(const Tensor kv, const Tensor scores,
                          const Tensor ape, const Tensor norm_weight,
                          int64_t ratio, double epsilon, Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
