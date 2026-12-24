#pragma once

#include "base/softplus.h"
#include "native/cuda/ops/pointwise/contiguous.h"

namespace infini::ops {

struct CudaSoftplusFunction {
  float beta;
  float threshold;

  template <typename T, typename Convert>
  __device__ T operator()(T value, size_t, Convert) const {
    const float x = Convert::template Cast<float>(value);
    const float scaled = x * beta;
    return scaled > threshold
               ? value
               : Convert::template Cast<T>(log1pf(expf(scaled)) / beta);
  }
};

template <typename Backend>
class CudaSoftplus : public Softplus {
 public:
  using Softplus::Softplus;

  static bool supports(const Tensor input, double, double, const Tensor out) {
    return contiguous_pointwise::Supports<Backend, true>(input, out);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, double beta, double threshold,
                  Tensor out) const override {
    contiguous_pointwise::Launch<Backend, true>(
        input, out,
        CudaSoftplusFunction{static_cast<float>(beta),
                             static_cast<float>(threshold)},
        stream_);
  }
};

}  // namespace infini::ops
