#ifndef INFINI_OPS_MARS_TRIL_KERNEL_H_
#define INFINI_OPS_MARS_TRIL_KERNEL_H_

#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/triangular/kernel.h"

namespace infini::ops {

template <>
class Operator<Tril, Device::Type::kMars>
    : public triangular_detail::CudaTriangular<Runtime<Device::Type::kMars>,
                                               Tril, false> {
 public:
  using triangular_detail::CudaTriangular<Runtime<Device::Type::kMars>, Tril,
                                          false>::CudaTriangular;
};

}  // namespace infini::ops

#endif
