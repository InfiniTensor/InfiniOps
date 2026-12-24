#ifndef INFINI_OPS_MARS_CHUNK_GATED_DELTA_RULE_KERNEL_H_
#define INFINI_OPS_MARS_CHUNK_GATED_DELTA_RULE_KERNEL_H_

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/chunk_gated_delta_rule/packed_bf16.cuh"

namespace infini::ops {

template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kMars>
    : public CudaChunkGatedDeltaRule<Runtime<Device::Type::kMars>,
                                 chunk_gated_delta_rule_detail::PackedBf16> {
 public:
  using CudaChunkGatedDeltaRule<
      Runtime<Device::Type::kMars>,
      chunk_gated_delta_rule_detail::PackedBf16>::CudaChunkGatedDeltaRule;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_CHUNK_GATED_DELTA_RULE_KERNEL_H_
