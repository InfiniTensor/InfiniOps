#ifndef INFINI_OPS_MARS_PLE_PAGED_NGRAM_IDS_KERNEL_H_
#define INFINI_OPS_MARS_PLE_PAGED_NGRAM_IDS_KERNEL_H_
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/ple_paged_ngram_ids/kernel.h"
namespace infini::ops {
template <>
class Operator<PlePagedNgramIds, Device::Type::kMars>
    : public CudaPlePagedNgramIds<Runtime<Device::Type::kMars>> {
 public:
  bool capture_safe() const override { return true; }
  using CudaPlePagedNgramIds<Runtime<Device::Type::kMars>>::CudaPlePagedNgramIds;
};
}  // namespace infini::ops
#endif
