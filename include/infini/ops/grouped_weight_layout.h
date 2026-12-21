#ifndef INFINI_OPS_GROUPED_WEIGHT_LAYOUT_H_
#define INFINI_OPS_GROUPED_WEIGHT_LAYOUT_H_

#include <cstddef>
#include <vector>

#include "device.h"

namespace infini::ops {

// Storage contract shared by the packer and the grouped GEMM consumer.
// An empty shape keeps the logical ND layout. Callers must also check
// registration of both providers in the selected build.
inline std::vector<std::size_t> PackedInt8ExpertShape(Device::Type device,
                                                      std::size_t experts,
                                                      std::size_t k,
                                                      std::size_t n) {
  if (device != Device::Type::kAscend || !experts || !k || !n || k % 16 != 0 ||
      n % 32 != 0)
    return {};
  return {experts, n / 32, k / 16, 16, 32};
}

// Grouped BF16 projections use a contiguous [expert, out, in] source.
inline std::vector<std::size_t> PackedBf16ExpertShape(Device::Type device,
                                                      std::size_t experts,
                                                      std::size_t out,
                                                      std::size_t in) {
  if (device != Device::Type::kAscend || !experts || !out || !in ||
      out % 16 != 0 || in % 16 != 0)
    return {};
  return {experts, in / 16, out / 16, 16, 16};
}

}  // namespace infini::ops
#endif
