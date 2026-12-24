#pragma once

#include "base/tanh.h"
#include "native/cuda/ops/pointwise/contiguous.h"

namespace infini::ops {

struct CudaTanhFunction {
  template <typename T, typename Convert>
  __device__ T operator()(T value, size_t, Convert) const {
    return Convert::template Cast<T>(
        tanhf(Convert::template Cast<float>(value)));
  }
};

template <typename Backend>
class CudaTanh : public Tanh {
 public:
  using Tanh::Tanh;

  static bool supports(const Tensor input, const Tensor out) {
    return contiguous_pointwise::Supports<Backend, true>(input, out);
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, Tensor out) const override {
    contiguous_pointwise::Launch<Backend, true>(input, out, CudaTanhFunction{},
                                                stream_);
  }
};

}  // namespace infini::ops
