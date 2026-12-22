#ifndef INFINI_OPS_NVIDIA_PLE_EMBEDDING_LOOKUP_KERNEL_H_
#define INFINI_OPS_NVIDIA_PLE_EMBEDDING_LOOKUP_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/ple_embedding_lookup/kernel.h"

namespace infini::ops {

template <>
class Operator<PleEmbeddingLookup, Device::Type::kNvidia>
    : public CudaPleEmbeddingLookup<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaPleEmbeddingLookup<
      Runtime<Device::Type::kNvidia>>::CudaPleEmbeddingLookup;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops
#endif
