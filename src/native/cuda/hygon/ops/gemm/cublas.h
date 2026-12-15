#ifndef INFINI_OPS_HYGON_GEMM_CUBLAS_H_
#define INFINI_OPS_HYGON_GEMM_CUBLAS_H_

#include "native/cuda/hygon/blas.h"
#include "native/cuda/ops/gemm/blas.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kHygon>
    : public BlasGemm<Blas<Device::Type::kHygon>> {
 public:
  using BlasGemm<Blas<Device::Type::kHygon>>::BlasGemm;
  bool capture_safe() const override { return true; }

 protected:
  Blas<Device::Type::kHygon>::BlasHandle GetHandle() const override {
    return handle_;
  }

 private:
  // Resolve the per-thread BLAS handle before stream capture begins.
  Blas<Device::Type::kHygon>::BlasHandle handle_ =
      BlasGemm<Blas<Device::Type::kHygon>>::GetHandle();
};

}  // namespace infini::ops

#endif
