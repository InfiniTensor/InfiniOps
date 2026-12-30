#ifndef INFINI_OPS_NINETOOTHED_GELU_H_
#define INFINI_OPS_NINETOOTHED_GELU_H_

#include <cassert>
#include <cstdint>
#include <string>
#include <vector>

#include "base/gelu.h"
#include "data_type.h"
#include "gelu/infini_ops_ninetoothed_gelu.h"
#include "gelu_tanh/infini_ops_ninetoothed_gelu_tanh.h"
#include "ninetoothed/tensor.h"

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kNvidia, 9> : public Gelu {
 public:
  using Gelu::Gelu;
  using Gelu::operator();

  static bool supports(const Tensor input, const std::string& approximate,
                       const Tensor out) {
    if (approximate != "none" && approximate != "tanh") {
      return false;
    }
    if (input.ndim() < 2 || input.ndim() > 4) {
      return false;
    }
    if (input.shape() != out.shape() || input.dtype() != out.dtype()) {
      return false;
    }
    return ninetoothed::DataTypeIndex(input.dtype()) >= 0;
  }

  void operator()(const Tensor input, const std::string approximate,
                  Tensor out) const override {
    if (out.numel() == 0) {
      return;
    }
    assert((approximate == "none" || approximate == "tanh") &&
           "`Gelu` requires `approximate` to be `none` or `tanh`");
    assert(input.dtype() == out.dtype() &&
           "NineToothed `Gelu` requires input and output tensors with the "
           "same dtype");
    assert(input.shape() == out.shape() &&
           "NineToothed `Gelu` requires input and output tensors with the "
           "same shape");
    assert((input.ndim() == 2 || input.ndim() == 3 || input.ndim() == 4) &&
           "NineToothed `Gelu` currently supports rank-2, rank-3, and rank-4 "
           "tensors");

    const int dtype_index = ninetoothed::DataTypeIndex(input.dtype());
    assert(dtype_index >= 0 &&
           "NineToothed `Gelu` supports only float16, bfloat16, and float32");

    ninetoothed::Tensor input_tensor(input);
    ninetoothed::Tensor out_tensor(out);

    // NOTE(verify-on-gpu): public tensor order mirrors the ntops `gelu`
    // premake (input, output); the trailing runtime arguments mirror
    // `gelu/build.py`'s non-meta configuration entries (ndim, dtype). The
    // erf and tanh variants are separate AOT kernels (see `gelu/build.py`).
    NineToothedResult result;
    if (approximate == "tanh") {
      result = launch_infini_ops_ninetoothed_gelu_tanh(
          static_cast<NineToothedStream>(stream_), input_tensor, out_tensor,
          static_cast<int>(input.ndim()), dtype_index);
    } else {
      result = launch_infini_ops_ninetoothed_gelu(
          static_cast<NineToothedStream>(stream_), input_tensor, out_tensor,
          static_cast<int>(input.ndim()), dtype_index);
    }

    assert(result == 0 && "NineToothed `Gelu` launch failed");
  }
};

}  // namespace infini::ops

#endif
