#ifndef INFINI_OPS_BASE_SILU_AND_MUL_QUANT_H_
#define INFINI_OPS_BASE_SILU_AND_MUL_QUANT_H_

#include <cstdint>
#include <functional>
#include <optional>

#include "operator.h"

namespace infini::ops {

// Custom fused SwiGLU activation (`silu(gate) * up`, the `silu_and_mul` contract
// of vLLM/FlashInfer) followed by per-token-group int8 quantization, placed
// between the two grouped GEMMs of a W4A8 MoE. `format` follows `MoeExpandInput`:
// 0 keeps the input dtype, 1 emits int8 + per-group fp32 scale, 2 emits the
// packed int8 decode layout + per-group scale.
class SiluAndMulQuant : public Operator<SiluAndMulQuant> {
 public:
  SiluAndMulQuant(const Tensor input, const int64_t format, Tensor out,
                  std::optional<Tensor> out_scale)
      : input_metadata_{input},
        out_metadata_{out},
        out_scale_metadata_{out_scale},
        format_{format},
        hidden_size_{out.size(out.ndim() - 1)},
        device_index_{out.device().index()} {
    Validate(input, out, out_scale);
  }

  virtual void operator()(const Tensor input, const int64_t format, Tensor out,
                          std::optional<Tensor> out_scale) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor input, const Tensor out,
                            const std::optional<Tensor> out_scale) const {
    const std::equal_to<Tensor> same_metadata;
    const auto same_optional = out_scale_metadata_.has_value() ==
                                   out_scale.has_value() &&
                               (!out_scale_metadata_ ||
                                same_metadata(*out_scale_metadata_, *out_scale));
    const auto matches = same_metadata(input_metadata_, input) &&
                         same_metadata(out_metadata_, out) && same_optional;
    assert(matches && "`SiluAndMulQuant` call metadata must match descriptor");
  }

  int64_t format_{0};

  Tensor::Size hidden_size_{0};

  int device_index_{0};

  Tensor input_metadata_;

  Tensor out_metadata_;

  std::optional<Tensor> out_scale_metadata_;

 private:
  void Validate(const Tensor input, const Tensor out,
                const std::optional<Tensor>& out_scale) const {
    assert(input.ndim() == 2 && input.IsContiguous() && out.ndim() == 2 &&
           out.IsContiguous() &&
           "`SiluAndMulQuant` requires contiguous 2D `input` and `out`");
    assert(input.size(0) == out.size(0) &&
           input.size(1) == 2 * out.size(1) &&
           "`SiluAndMulQuant` requires `input` last dimension to be twice the "
           "output last dimension");
    assert(format_ >= 0 && format_ <= 2 &&
           "`SiluAndMulQuant` requires `format` in [0, 2]");
    assert((format_ == 0 ? out.dtype() == input.dtype()
                         : out.dtype() == DataType::kInt8) &&
           "`SiluAndMulQuant` output dtype must follow `format`");
    if (format_ == 0) {
      assert(!out_scale &&
             "`SiluAndMulQuant` does not accept `out_scale` for format 0");
    } else {
      assert(out_scale && out_scale->ndim() == 2 &&
             out_scale->size(0) == out.size(0) && out_scale->size(1) == 1 &&
             out_scale->dtype() == DataType::kFloat32 &&
             out_scale->IsContiguous() &&
             "`SiluAndMulQuant` requires fp32 `out_scale` of shape "
             "`[rows, 1]` for quantized formats");
    }
    assert(out.device() == input.device() &&
           (!out_scale || out_scale->device() == input.device()) &&
           "`SiluAndMulQuant` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_SILU_AND_MUL_QUANT_H_
