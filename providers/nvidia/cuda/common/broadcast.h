#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace infini::ops::nvidia {
// Right-align the two operands. Leading and singleton dimensions use zero strides.
constexpr int max_rank = 4;

struct Broadcast {
  std::size_t extent[max_rank]{1, 1, 1, 1};
  std::size_t input_stride[max_rank]{};
  std::size_t other_stride[max_rank]{};
};

inline Broadcast broadcast(const Tensor &input, const Tensor &other, const Tensor &out) {
  Broadcast metadata;
  const auto rank = out.ndim();
  const auto input_pad = rank - input.ndim();
  const auto other_pad = rank - other.ndim();
  for (std::size_t i = 0; i < rank; ++i) {
    const auto axis = max_rank - rank + i;
    metadata.extent[axis] = out.size(i);
    if (i >= input_pad && input.size(i - input_pad) != 1)
      metadata.input_stride[axis] = input.stride(i - input_pad);
    if (i >= other_pad && other.size(i - other_pad) != 1)
      metadata.other_stride[axis] = other.stride(i - other_pad);
  }
  return metadata;
}

__device__ inline void offsets(const Broadcast &metadata, std::size_t i,
                               std::size_t &a, std::size_t &b) {
  a = b = 0;
  std::size_t remaining = i;
  for (int axis = max_rank - 1; axis >= 0; --axis) {
    const auto coordinate = remaining % metadata.extent[axis];
    remaining /= metadata.extent[axis];
    a += coordinate * metadata.input_stride[axis];
    b += coordinate * metadata.other_stride[axis];
  }
}
} // namespace infini::ops::nvidia
