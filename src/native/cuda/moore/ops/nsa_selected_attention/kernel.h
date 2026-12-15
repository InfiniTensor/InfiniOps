#ifndef INFINI_OPS_MOORE_NSA_SELECTED_ATTENTION_KERNEL_H_
#define INFINI_OPS_MOORE_NSA_SELECTED_ATTENTION_KERNEL_H_
#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/nsa_selected_attention/kernel.h"
namespace infini::ops {
template <>
class Operator<NsaSelectedAttention, Device::Type::kMoore>
    : public CudaNsaSelectedAttention<Runtime<Device::Type::kMoore>> {
 public:
  using CudaNsaSelectedAttention<Runtime<Device::Type::kMoore>>::CudaNsaSelectedAttention;
};
}  // namespace infini::ops
#endif
