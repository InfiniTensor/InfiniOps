#ifndef INFINI_OPS_MARS_MROPE_KERNEL_H_
#define INFINI_OPS_MARS_MROPE_KERNEL_H_
#include "../../caster.cuh"
#include "../../runtime_.h"
#include "native/cuda/ops/mrope/kernel.h"
namespace infini::ops {
template <> class Operator<Mrope, Device::Type::kMars> : public CudaMrope<Runtime<Device::Type::kMars>> { public: using CudaMrope<Runtime<Device::Type::kMars>>::CudaMrope; };
}
#endif
