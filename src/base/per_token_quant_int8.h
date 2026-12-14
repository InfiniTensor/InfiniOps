#ifndef INFINI_OPS_BASE_PER_TOKEN_QUANT_INT8_H_
#define INFINI_OPS_BASE_PER_TOKEN_QUANT_INT8_H_

#include <cstdint>
#include <functional>

#include "operator.h"

namespace infini::ops {

// Per-token dynamic int8 quantization following vLLM's
// `per_token_quant_int8` wrapper: `out = round(input / scale)` with one fp32
// `scale` per row.
class PerTokenQuantInt8 : public Operator<PerTokenQuantInt8> {
 public:
  PerTokenQuantInt8(const Tensor input, Tensor out, Tensor scale)
      : input_metadata_{input},
        out_metadata_{out},
        scale_metadata_{scale},
        rows_{input.size(0)},
        device_index_{input.device().index()} {
    Validate(input, out, scale);
  }

  virtual void operator()(const Tensor input, Tensor out,
                          Tensor scale) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor input, const Tensor out,
                            const Tensor scale) const {
    const std::equal_to<Tensor> same_metadata;
    const auto matches = same_metadata(input_metadata_, input) &&
                         same_metadata(out_metadata_, out) &&
                         same_metadata(scale_metadata_, scale);
    assert(matches &&
           "`PerTokenQuantInt8` call metadata must match descriptor");
  }

  Tensor::Size rows_{0};

  int device_index_{0};

  Tensor input_metadata_;

  Tensor out_metadata_;

  Tensor scale_metadata_;

 private:
  void Validate(const Tensor input, const Tensor out,
                const Tensor scale) const {
    assert(input.ndim() == 2 && input.IsContiguous() &&
           "`PerTokenQuantInt8` requires a contiguous 2D `input`");
    assert(out.ndim() == 2 && out.shape() == input.shape() &&
           out.dtype() == DataType::kInt8 && out.IsContiguous() &&
           "`PerTokenQuantInt8` requires a contiguous int8 `out` matching the "
           "input shape");
    assert(scale.ndim() == 2 && scale.size(0) == rows_ && scale.size(1) == 1 &&
           scale.dtype() == DataType::kFloat32 && scale.IsContiguous() &&
           "`PerTokenQuantInt8` requires fp32 `scale` of shape `[rows, 1]`");
    assert(out.device() == input.device() && scale.device() == input.device() &&
           "`PerTokenQuantInt8` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_PER_TOKEN_QUANT_INT8_H_
