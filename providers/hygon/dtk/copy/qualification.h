#pragma once

#include <infini/ops/contracts/copy.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infini::ops::hygon {
inline Support qualify_copy(const Context &context, const contracts::Copy::Args &args,
                            int current) {
  const auto type = args.input.dtype();
  if (type != DataType::kFloat32 && type != DataType::kFloat16 && type != DataType::kBFloat16 &&
      type != DataType::kInt32 && type != DataType::kInt64)
    return Support::No("Hygon Copy requires FP32, FP16, BF16, INT32 or INT64");
  constexpr auto max_elements =
      std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  if (args.out.numel() > max_elements)
    return Support::No("Hygon Copy exceeds the kernel index range");
  if (current < 0 || current != context.device.index())
    return Support::No("Hygon Copy requires its owning device");
  return Support::Yes();
}

inline void require_copy_launch_limits(std::size_t count, int max_threads,
                                       int max_grid_x) {
  if (max_threads < 128 || max_grid_x <= 0)
    throw std::invalid_argument("Hygon Copy requires valid device launch limits");

  // The frozen Hygon RuntimeUtils selects 128 or 256 threads.
  const auto block = max_threads >= 256 ? 256 : 128;
  if (count && (count - 1) / block + 1 > static_cast<std::size_t>(max_grid_x))
    throw std::invalid_argument("Hygon Copy exceeds the native grid range");
}
} // namespace infini::ops::hygon
