#ifndef INFINI_OPS_COMMON_OP_UTILS_REPEAT_INTERLEAVE_H_
#define INFINI_OPS_COMMON_OP_UTILS_REPEAT_INTERLEAVE_H_

#include <cassert>
#include <cstdint>
#include <optional>

#include "common/op_utils/validation.h"

namespace infini::ops::detail {

inline std::optional<int64_t> NormalizeRepeatInterleaveDim(
    std::optional<int64_t> dim, Tensor::Size rank) {
  if (dim) return validation::NormalizeDim(*dim, rank);
  return std::nullopt;
}

inline int64_t RepeatInterleaveInputSize(const Tensor& input,
                                         std::optional<int64_t> dim) {
  return static_cast<int64_t>(dim ? input.size(*dim) : input.numel());
}

inline int64_t ValidateRepeatInterleaveOutput(const Tensor& input,
                                              const Tensor& output,
                                              std::optional<int64_t> dim) {
  validation::AssertSameDevice({input, output});
  assert(input.dtype() == output.dtype() &&
         "Repeat interleave requires matching input and output dtypes.");
  if (!dim) {
    assert(output.ndim() == 1 && "Flattened repeats require a 1-D output.");
    return output.size(0);
  }

  const auto axis = static_cast<Tensor::Size>(*dim);
  assert(input.ndim() == output.ndim() &&
         "Repeat interleave ranks must match.");
  for (Tensor::Size i = 0; i < input.ndim(); ++i) {
    if (i != axis) {
      assert(input.size(i) == output.size(i) &&
             "Non-repeated dimensions must match.");
    }
  }
  return output.size(axis);
}

inline void AssertUniformRepeats(int64_t repeats, int64_t input_size,
                                 int64_t output_size) {
  assert(repeats >= 0 && "Repeats must be non-negative.");
  assert((repeats == 0 ? output_size == 0
                       : output_size % repeats == 0 &&
                             output_size / repeats == input_size) &&
         "Repeat interleave output size mismatch.");
}

inline void AssertTensorRepeats(const Tensor& repeats, const Tensor& input,
                                int64_t input_size) {
  validation::AssertSameDevice({repeats, input});
  assert((repeats.dtype() == DataType::kInt32 ||
          repeats.dtype() == DataType::kInt64) &&
         "Tensor repeats must be int32 or int64.");
  assert(repeats.ndim() <= 1 &&
         (repeats.numel() == 1 || repeats.numel() == input_size) &&
         "Repeat counts must be scalar, length one, or match the input axis.");
}

}  // namespace infini::ops::detail

#endif  // INFINI_OPS_COMMON_OP_UTILS_REPEAT_INTERLEAVE_H_
