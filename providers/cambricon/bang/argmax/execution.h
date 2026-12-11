#pragma once

#include <infini/ops/runtime.h>

#include "launch.h"

#include <limits>
#include <optional>

namespace infini::ops::cambricon::argmax {
inline bool supports(const Tensor &input, std::optional<std::int64_t> dim,
                     bool keepdim, const Tensor &out, bool reduced = false) {
  const auto count = input.numel();
  const auto dtype = input.dtype();
  if (input.device().type() != Device::Type::kCambricon ||
      input.device().index() < 0 ||
      (dtype != DataType::kFloat32 && !(reduced && (dtype == DataType::kFloat16 || dtype == DataType::kBFloat16))) ||
      !count || count > std::numeric_limits<std::int32_t>::max() ||
      !input.IsContiguous() || !input.data() || dim || keepdim ||
      input.device() != out.device() || out.ndim() != 0 ||
      out.dtype() != DataType::kInt64 || !out.IsContiguous() || !out.data())
    return false;
  const auto a = reinterpret_cast<std::uintptr_t>(input.data());
  const auto b = reinterpret_cast<std::uintptr_t>(out.data());
  const auto width = input.element_size();
  if (a % width || b % alignof(std::int64_t))
    return false;
  return b > a ? b - a >= count * width : a - b >= sizeof(std::int64_t);
}

inline void execute(void *stream, const Tensor &input, const Tensor &out) {
  CambriconArgmaxLaunch(static_cast<cnrtQueue_t>(stream), input.data(),
                        const_cast<void *>(out.data()),
                        static_cast<std::int32_t>(input.numel()), input.element_size(),
                        input.dtype() == DataType::kFloat16 ? 0x7c00U :
                        input.dtype() == DataType::kBFloat16 ? 0x7f80U : 0x7f800000U);
  CNRT_CHECK(cnrtGetLastError());
}
} // namespace infini::ops::cambricon::argmax
