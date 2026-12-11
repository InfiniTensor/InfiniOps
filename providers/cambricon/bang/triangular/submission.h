#pragma once

#include <infini/ops/runtime.h>

#include "native/cambricon/dense_triangle.h"

#include <climits>
#include <cstdint>

namespace infini::ops::cambricon::triangular {

inline bool supports(const Tensor &input, const Tensor &out) {
  if (input.device().type() != Device::Type::kCambricon ||
      input.device().index() < 0 || input.dtype() != DataType::kFloat32 ||
      input.dtype() != out.dtype() || input.shape() != out.shape() ||
      input.device() != out.device() || input.ndim() < 2 ||
      !input.IsContiguous() || !out.IsContiguous() || !input.data() || !out.data())
    return false;
  std::size_t count = 1;
  for (auto dimension : input.shape()) {
    if (!dimension || dimension > INT_MAX || count > std::size_t(INT_MAX) / dimension)
      return false;
    count *= dimension;
  }
  const auto in = reinterpret_cast<std::uintptr_t>(input.data());
  const auto dst = reinterpret_cast<std::uintptr_t>(out.data());
  if (in % sizeof(float) || dst % sizeof(float))
    return false;
  return in == dst || (in > dst ? in - dst : dst - in) >= count * sizeof(float);
}

inline void submit(void *stream, const Tensor &input, const Tensor &out,
                   std::int64_t diagonal, bool lower) {
  DenseTriangleLaunch(static_cast<cnrtQueue_t>(stream), input.data(),
                      const_cast<void *>(out.data()), out.numel(), out.size(-2),
                      out.size(-1), diagonal, lower, sizeof(float));
  CNRT_CHECK(cnrtGetLastError());
}

} // namespace infini::ops::cambricon::triangular
