#ifndef INFINI_OPS_NVIDIA_PLE_PAGED_NGRAM_IDS_KERNEL_H_
#define INFINI_OPS_NVIDIA_PLE_PAGED_NGRAM_IDS_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/ple_paged_ngram_ids/kernel.h"

namespace infini::ops {

template <>
class Operator<PlePagedNgramIds, Device::Type::kNvidia>
    : public CudaPlePagedNgramIds<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaPlePagedNgramIds<
      Runtime<Device::Type::kNvidia>>::CudaPlePagedNgramIds;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops
#endif
