#ifndef INFINI_OPS_MARS_TRIU_KERNEL_H_
#define INFINI_OPS_MARS_TRIU_KERNEL_H_

#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/triangular/kernel.h"

namespace infini::ops {

template <>
class Operator<Triu, Device::Type::kMars>
    : public triangular_detail::CudaTriangular<Runtime<Device::Type::kMars>,
                                               Triu, true> {
 public:
  using triangular_detail::CudaTriangular<Runtime<Device::Type::kMars>, Triu,
                                          true>::CudaTriangular;
};

}  // namespace infini::ops

#endif
