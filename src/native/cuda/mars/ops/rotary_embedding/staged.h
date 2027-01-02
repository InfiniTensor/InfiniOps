#ifndef INFINI_OPS_MARS_ROTARY_EMBEDDING_STAGED_H_
#define INFINI_OPS_MARS_ROTARY_EMBEDDING_STAGED_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/rotary_embedding/kernel.h"

namespace infini::ops {

// Matches the intermediate dtype rounding of HF apply_rotary_pos_emb.
// Uses slot 2 to avoid colliding with the Torch RotaryEmbedding at slot 1.
template <>
class Operator<RotaryEmbedding, Device::Type::kMars, 2>
    : public CudaRotaryEmbedding<Runtime<Device::Type::kMars>, true> {
 public:
  using CudaRotaryEmbedding<Runtime<Device::Type::kMars>,
                            true>::CudaRotaryEmbedding;
};

}  // namespace infini::ops
#endif
