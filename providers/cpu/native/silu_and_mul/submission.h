#pragma once

#include <infini/ops/runtime.h>
#include <infini/rt/cpu/data_type_.h>

#include <cmath>
#include <type_traits>

namespace infini::ops::cpu {

struct SiluAndMulLayout {
  Tensor::Size elements, width, rank;
  bool input_contiguous, output_contiguous;
};

inline std::size_t silu_and_mul_offset(std::size_t index, std::size_t rank,
                                      const Tensor::Size *shape, const Tensor::Stride *strides) {
  std::size_t offset = 0;
  for (std::size_t i = rank; i-- > 0;) {
    offset += (index % shape[i]) * strides[i];
    index /= shape[i];
  }
  return offset;
}

template <class T>
void submit_silu_and_mul(const void *input, void *output, SiluAndMulLayout layout,
                        const Tensor::Size *input_shape, const Tensor::Stride *input_strides,
                        const Tensor::Size *output_shape, const Tensor::Stride *output_strides) {
  const auto *source = static_cast<const T *>(input);
  auto *dest = static_cast<T *>(output);
  const auto load = [](T value) {
    if constexpr (std::is_floating_point_v<T>)
      return value;
    else
      return value.ToFloat();
  };
  // Preserve the pinned CPU computation's double sigmoid and its rounding
  // back to the accumulation type before the two multiplications.
#pragma omp parallel for
  for (Tensor::Size i = 0; i < layout.elements; ++i) {
    const auto gate_index = (i / layout.width) * 2 * layout.width + i % layout.width;
    const auto up_index = gate_index + layout.width;
    const auto gate_offset = layout.input_contiguous
                                 ? gate_index : silu_and_mul_offset(gate_index, layout.rank, input_shape, input_strides);
    const auto up_offset = layout.input_contiguous
                               ? up_index : silu_and_mul_offset(up_index, layout.rank, input_shape, input_strides);
    const auto out_offset = layout.output_contiguous
                                ? i : silu_and_mul_offset(i, layout.rank, output_shape, output_strides);
    const auto gate = load(source[gate_offset]);
    using Compute = std::remove_cv_t<decltype(gate)>;
    const auto sigmoid = static_cast<Compute>(1.0 / (1.0 + std::exp(-static_cast<double>(gate))));
    const auto swish = gate * sigmoid;
    const auto result = swish * load(source[up_offset]);
    if constexpr (std::is_floating_point_v<T>)
      dest[out_offset] = result;
    else
      dest[out_offset] = T::FromFloat(result);
  }
}

} // namespace infini::ops::cpu
