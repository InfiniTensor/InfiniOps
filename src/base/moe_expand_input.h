#ifndef INFINI_OPS_BASE_MOE_EXPAND_INPUT_H_
#define INFINI_OPS_BASE_MOE_EXPAND_INPUT_H_

#include <cstdint>
#include <functional>
#include <optional>

#include "operator.h"

namespace infini::ops {

// Custom gather + per-token-group int8 quantization used to materialize the
// expert-sorted activation matrix of a count-based grouped MoE. Row `p` of the
// output is built from `hidden_states[inv_pos[p] / top_k]`. `format` selects the
// output representation: 0 keeps the input dtype, 1 emits int8 with a per-group
// fp32 scale, 2 emits the packed int8 decode layout with a per-group scale.
class MoeExpandInput : public Operator<MoeExpandInput> {
 public:
  MoeExpandInput(const Tensor hidden_states, const Tensor inv_pos,
                 const int64_t top_k, const int64_t group_size,
                 const int64_t format, Tensor expand_states,
                 std::optional<Tensor> expand_scales)
      : hidden_states_metadata_{hidden_states},
        inv_pos_metadata_{inv_pos},
        expand_states_metadata_{expand_states},
        expand_scales_metadata_{expand_scales},
        top_k_{top_k},
        group_size_{group_size},
        format_{format},
        device_index_{hidden_states.device().index()} {
    Validate(hidden_states, inv_pos, expand_states, expand_scales);
  }

  virtual void operator()(const Tensor hidden_states, const Tensor inv_pos,
                          const int64_t top_k, const int64_t group_size,
                          const int64_t format, Tensor expand_states,
                          std::optional<Tensor> expand_scales) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor hidden_states, const Tensor inv_pos,
                            const Tensor expand_states,
                            const std::optional<Tensor> expand_scales) const {
    const std::equal_to<Tensor> same_metadata;
    const auto same_optional =
        expand_scales_metadata_.has_value() == expand_scales.has_value() &&
        (!expand_scales_metadata_ ||
         same_metadata(*expand_scales_metadata_, *expand_scales));
    const auto matches = same_metadata(hidden_states_metadata_, hidden_states) &&
                         same_metadata(inv_pos_metadata_, inv_pos) &&
                         same_metadata(expand_states_metadata_, expand_states) &&
                         same_optional;
    assert(matches && "`MoeExpandInput` call metadata must match descriptor");
  }

  int64_t top_k_{0};

  int64_t group_size_{0};

  int64_t format_{0};

  int device_index_{0};

  Tensor hidden_states_metadata_;

  Tensor inv_pos_metadata_;

  Tensor expand_states_metadata_;

  std::optional<Tensor> expand_scales_metadata_;

 private:
  void Validate(const Tensor hidden_states, const Tensor inv_pos,
                const Tensor expand_states,
                const std::optional<Tensor> expand_scales) const {
    assert(hidden_states.ndim() == 2 && hidden_states.IsContiguous() &&
           "`MoeExpandInput` requires a contiguous 2D `hidden_states`");
    assert(inv_pos.ndim() == 1 && inv_pos.IsContiguous() &&
               inv_pos.dtype() == DataType::kInt32 &&
           "`MoeExpandInput` requires a contiguous int32 1D `inv_pos`");
    assert(top_k_ > 0 && group_size_ > 0 && format_ >= 0 && format_ <= 2 &&
           "`MoeExpandInput` requires positive `top_k`/`group_size` and "
           "`format` in [0, 2]");
    assert(expand_states.ndim() == 2 && expand_states.IsContiguous() &&
           expand_states.size(0) == inv_pos.numel() &&
           expand_states.size(1) == hidden_states.size(1) &&
           "`MoeExpandInput` requires contiguous `expand_states` of shape "
           "`[inv_pos.numel(), hidden]`");
    assert((format_ == 0 ? expand_states.dtype() == hidden_states.dtype()
                         : expand_states.dtype() == DataType::kInt8) &&
           "`MoeExpandInput` output dtype must follow `format`");
    if (format_ == 0) {
      assert(!expand_scales &&
             "`MoeExpandInput` does not accept `expand_scales` for format 0");
    } else {
      assert(expand_scales && expand_scales->ndim() == 2 &&
             expand_scales->size(0) == inv_pos.numel() &&
             expand_scales->size(1) == 1 &&
             expand_scales->dtype() == DataType::kFloat32 &&
             expand_scales->IsContiguous() &&
             "`MoeExpandInput` requires fp32 `expand_scales` of shape "
             "`[inv_pos.numel(), 1]` for quantized formats");
    }

    const auto same_device = [&](const Tensor tensor) {
      return tensor.device() == hidden_states.device();
    };
    assert(same_device(inv_pos) && same_device(expand_states) &&
           (!expand_scales || same_device(*expand_scales)) &&
           "`MoeExpandInput` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_MOE_EXPAND_INPUT_H_
