#ifndef INFINI_OPS_MARS_PLE_EMBEDDING_LOOKUP_KERNEL_H_
#define INFINI_OPS_MARS_PLE_EMBEDDING_LOOKUP_KERNEL_H_
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/ple_embedding_lookup/kernel.h"
namespace infini::ops {
template <>
class Operator<PleEmbeddingLookup, Device::Type::kMars>
    : public CudaPleEmbeddingLookup<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaPleEmbeddingLookup<Runtime<Device::Type::kMars>>::CudaPleEmbeddingLookup;
};
}  // namespace infini::ops
#endif
