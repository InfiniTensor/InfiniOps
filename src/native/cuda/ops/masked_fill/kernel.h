#pragma once

#include <cassert>

#include "base/masked_fill.h"
#include "native/cuda/ops/pointwise/contiguous.h"

namespace infini::ops {

struct CudaMaskedFillFunction {
  const bool* mask;
  size_t mask_count;
  double value;
  const void* value_ptr;

  template <typename T, typename Convert>
  __device__ T operator()(T input, size_t index, Convert) const {
    if (!mask[index % mask_count]) return input;
    return value_ptr ? *static_cast<const T*>(value_ptr)
                     : Convert::template Cast<T>(value);
  }
};

template <typename Backend>
class CudaMaskedFill : public MaskedFill {
 public:
  using MaskedFill::MaskedFill;

  static bool supports(const Tensor input, const Tensor mask, double,
                       const Tensor out) {
    if (!contiguous_pointwise::Supports<Backend>(input, out) ||
        mask.device() != out.device() || mask.dtype() != DataType::kBool ||
        !mask.IsContiguous() || mask.ndim() > out.ndim()) {
      return false;
    }
    // The contiguous mask may repeat across leading dimensions.
    size_t first = 0;
    while (first < mask.ndim() && mask.size(first) == 1) ++first;
    const size_t offset = out.ndim() - mask.ndim();
    for (size_t i = first; i < mask.ndim(); ++i) {
      if (mask.size(i) != out.size(offset + i)) return false;
    }
    return true;
  }

  static bool supports(const Tensor input, const Tensor mask,
                       const Tensor value, const Tensor out) {
    return supports(input, mask, 0.0, out) && value.ndim() == 0 &&
           value.device() == out.device() && value.dtype() == out.dtype();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor mask, double value,
                  Tensor out) const override {
    assert(supports(input, mask, value, out));
    contiguous_pointwise::Launch<Backend>(
        input, out,
        CudaMaskedFillFunction{static_cast<const bool*>(mask.data()),
                               mask.numel(), value, nullptr},
        stream_);
  }

  void operator()(const Tensor input, const Tensor mask, const Tensor value,
                  Tensor out) const override {
    assert(supports(input, mask, value, out));
    contiguous_pointwise::Launch<Backend>(
        input, out,
        CudaMaskedFillFunction{static_cast<const bool*>(mask.data()),
                               mask.numel(), 0.0, value.data()},
        stream_);
  }
};

}  // namespace infini::ops
