#pragma once

#include <infini/ops/runtime.h>

#include <cstddef>
#include <optional>

namespace infini::ops::movement {

// Element counts only. A prepared plan can be rebound to different addresses.
struct CopyRows {
  std::size_t rows, width, src_pitch, dst_pitch;
};

// Called after Copy V1 has checked dtype, broadcasting, spans and aliasing.
// A scalar, a column broadcast or a non-unit inner stride needs the general path.
inline std::optional<CopyRows> copy_rows(const Tensor &input, const Tensor &out) {
  if (out.ndim() != 2 || !out.numel() || input.ndim() == 0 ||
      input.size(input.ndim() - 1) != out.size(1) ||
      input.stride(input.ndim() - 1) != 1 || out.stride(1) != 1 ||
      (input.shape() == out.shape() && input.IsContiguous() && out.IsContiguous()))
    return std::nullopt;

  const auto pitch = input.ndim() == 2 && input.size(0) != 1 ? input.stride(0) : 0;
  return CopyRows{out.size(0), out.size(1), static_cast<std::size_t>(pitch),
                  static_cast<std::size_t>(out.stride(0))};
}

} // namespace infini::ops::movement
