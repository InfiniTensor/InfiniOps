#ifndef INFINI_OPS_NINETOOTHED_SILU_H_
#define INFINI_OPS_NINETOOTHED_SILU_H_

#include <cassert>
#include <cstdint>

#include "base/silu.h"
#include "data_type.h"
#include "ninetoothed/tensor.h"
#include "silu/infini_ops_ninetoothed_silu.h"

namespace infini::ops {

template <>
class Operator<Silu, Device::Type::kNvidia, 9> : public Silu {
 public:
  using Silu::Silu;
  using Silu::operator();

  static bool supports(const Tensor input, const Tensor out) {
    if (input.ndim() < 2 || input.ndim() > 4) {
      return false;
    }
    if (input.shape() != out.shape() || input.dtype() != out.dtype()) {
      return false;
    }
    return ninetoothed::DataTypeIndex(input.dtype()) >= 0;
  }

  void operator()(const Tensor input, Tensor out) const override {
    if (out.numel() == 0) {
      return;
    }
    assert(input.dtype() == out.dtype() &&
           "NineToothed `Silu` requires input and output tensors with the "
           "same dtype");
    assert(input.shape() == out.shape() &&
           "NineToothed `Silu` requires input and output tensors with the "
           "same shape");
    assert((input.ndim() == 2 || input.ndim() == 3 || input.ndim() == 4) &&
           "NineToothed `Silu` currently supports rank-2, rank-3, and rank-4 "
           "tensors");

    const int dtype_index = ninetoothed::DataTypeIndex(input.dtype());
    assert(dtype_index >= 0 &&
           "NineToothed `Silu` supports only float16, bfloat16, and float32");

    ninetoothed::Tensor input_tensor(input);
    ninetoothed::Tensor out_tensor(out);

    // NOTE(verify-on-gpu): public tensor order mirrors the ntops `silu`
    // premake (input, output); the trailing runtime arguments mirror
    // `silu/build.py`'s non-meta configuration entries (ndim, dtype).
    NineToothedResult result = launch_infini_ops_ninetoothed_silu(
        static_cast<NineToothedStream>(stream_), input_tensor, out_tensor,
        static_cast<int>(input.ndim()), dtype_index);

    assert(result == 0 && "NineToothed `Silu` launch failed");
  }
};

}  // namespace infini::ops

#endif
