#ifndef INFINI_OPS_MARS_GEMM_HCBLAS_H_
#define INFINI_OPS_MARS_GEMM_HCBLAS_H_

#include "native/cuda/mars/blas.h"
#include "native/cuda/ops/gemm/blas.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kMars>
    : public BlasGemm<Blas<Device::Type::kMars>> {
 public:
  using Base = BlasGemm<Blas<Device::Type::kMars>>;
  using Base::Base;

  // Initialize the worker's thread-local handle before stream capture.
  bool capture_safe() const override {
    return this->GetHandle() != nullptr;
  }
};

}  // namespace infini::ops

#endif
