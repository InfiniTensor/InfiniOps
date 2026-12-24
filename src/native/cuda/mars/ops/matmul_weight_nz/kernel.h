#ifndef INFINI_OPS_MARS_MATMUL_WEIGHT_NZ_KERNEL_H_
#define INFINI_OPS_MARS_MATMUL_WEIGHT_NZ_KERNEL_H_
#include "base/matmul_weight_nz.h"
#include "native/cuda/mars/blas.h"
#include "native/cuda/ops/gemm/blas.h"
namespace infini::ops {
template <> class Operator<MatmulWeightNz, Device::Type::kMars, 0>
    : public MatmulWeightNz, public BlasGemm<Blas<Device::Type::kMars>> {
 public:
  Operator(const Tensor input, const Tensor weight, Tensor out)
      : MatmulWeightNz(input, weight, out), BlasGemm<Blas<Device::Type::kMars>>(input, weight, out) {}
  void operator()(const Tensor input, const Tensor weight, Tensor out) const override {
    BlasGemm<Blas<Device::Type::kMars>>::operator()(input, weight, out);
  }
};
}
#endif
