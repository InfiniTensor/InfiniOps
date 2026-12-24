#pragma once

#include <infini/ops/runtime.h>

#include <cstdint>
#include <limits>
#include <optional>

namespace infini::ops::cuda_style::causal_conv {

inline constexpr std::size_t kHistory = 3;

inline constexpr bool history_fits(std::size_t tokens) {
  return tokens <= std::size_t(std::numeric_limits<std::int64_t>::max() - kHistory);
}

inline constexpr bool grid_fits(std::size_t requests, std::size_t channels) {
  return requests < std::size_t(std::numeric_limits<int>::max()) && channels <= 65535;
}

// Shared by the native and activated kernels after contract validation.
inline std::size_t request_count(const Tensor &input, const std::optional<Tensor> &cu) {
  return cu ? cu->size(0) - 1 : input.size(0);
}

inline Support qualify_geometry(const Tensor &input, const Tensor &weight,
                                const std::optional<Tensor> &cu, const std::optional<Tensor> &read,
                                const std::optional<Tensor> &write) {
  if (weight.size(2) != kHistory + 1 || !history_fits(input.size(1)) ||
      !grid_fits(request_count(input, cu), input.size(2)))
    return Support::No("pinned causal convolution requires K4 and bounded history/grid");
  for (const auto *index : {&cu, &read, &write})
    if (*index && !(*index)->IsContiguous())
      return Support::No("pinned causal convolution requires contiguous index storage");
  return Support::Yes();
}

} // namespace infini::ops::cuda_style::causal_conv
