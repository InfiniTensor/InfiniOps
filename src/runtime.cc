#include <infini/ops/runtime.h>
#include <infini/ops/detail/output_layout.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infini::ops {
TensorMetadata::TensorMetadata(const Tensor &tensor)
    : shape(tensor.shape().begin(), tensor.shape().end()),
      strides(tensor.strides().begin(), tensor.strides().end()),
      dtype(tensor.dtype()), device(tensor.device()) {}

namespace detail {
#include "compat/binary_broadcast.inc"

std::size_t strided_offset(const Tensor &tensor, std::size_t index) {
  std::size_t offset = 0;
  for (std::size_t i = tensor.ndim(); i > 0; --i) {
    const auto coord = index % tensor.size(i - 1);
    index /= tensor.size(i - 1);
    offset += coord * static_cast<std::size_t>(tensor.stride(i - 1));
  }
  return offset;
}
std::size_t broadcast_offset(const Tensor &input, const Tensor &out,
                             std::size_t index) {
  std::size_t offset = 0;
  for (std::size_t i = out.ndim(); i > 0; --i) {
    const auto coord = index % out.size(i - 1);
    index /= out.size(i - 1);
    if (i > out.ndim() - input.ndim()) {
      const auto axis = i - 1 - (out.ndim() - input.ndim());
      if (input.size(axis) != 1)
        offset += coord * static_cast<std::size_t>(input.stride(axis));
    }
  }
  return offset;
}
} // namespace detail
} // namespace infini::ops
