#include "submission.h"

#include <cstring>

namespace infini::ops::cpu {
void submit_cat(const std::vector<Tensor> &inputs, std::size_t axis, const Tensor &out) {
  const auto element_size = out.element_size();
  auto *dst = static_cast<char *>(const_cast<void *>(out.data()));
  std::size_t axis_offset = 0;
  for (const auto &input : inputs) {
    const auto *src = static_cast<const char *>(input.data());
    for (std::size_t index = 0; index < input.numel(); ++index) {
      auto remaining = index;
      std::ptrdiff_t input_offset = 0, output_offset = 0;
      for (auto d = input.ndim(); d-- > 0;) {
        const auto coordinate = remaining % input.size(d);
        remaining /= input.size(d);
        input_offset += coordinate * input.stride(d);
        output_offset += (coordinate + (d == axis ? axis_offset : 0)) * out.stride(d);
      }
      std::memcpy(dst + output_offset * element_size, src + input_offset * element_size, element_size);
    }
    axis_offset += input.size(axis);
  }
}
} // namespace infini::ops::cpu
