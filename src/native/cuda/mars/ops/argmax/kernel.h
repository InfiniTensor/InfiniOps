#ifndef INFINI_OPS_MARS_ARGMAX_KERNEL_H_
#define INFINI_OPS_MARS_ARGMAX_KERNEL_H_
#include "../../caster.cuh"
#include "../../runtime_.h"
#include "native/cuda/ops/argmax/kernel.h"
namespace infini::ops { template <> class Operator<Argmax, Device::Type::kMars> : public CudaArgmax<Runtime<Device::Type::kMars>> { public: using CudaArgmax<Runtime<Device::Type::kMars>>::CudaArgmax; }; }
#endif
