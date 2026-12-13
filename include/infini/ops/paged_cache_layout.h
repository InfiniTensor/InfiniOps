#ifndef INFINI_OPS_PAGED_CACHE_LAYOUT_H_
#define INFINI_OPS_PAGED_CACHE_LAYOUT_H_

#include <type_traits>

#include "device.h"

namespace infini::ops {

// Physical layout of a paged KV-cache pool for a device type. Some vendor
// paged-attention kernels address the pool with hard-coded head-major
// offsets ([K/V][block][head][page][dim]) that ignore declared strides; on
// those devices the engine must allocate the pool head-major and hand out
// the matching permuted view, or cached data lands at the wrong offsets.
// Devices whose kernels honor declared strides use the canonical
// block-major layout. Callers (e.g. the serving engine's cache pool
// allocator) must consult this instead of hard-coding device names.
//
// This is a device CONTRACT, not a configuration: the kunlun vendor
// paged-attention kernels address the pool with fixed head-major offsets
// and never read declared strides, so kunlun is unconditionally
// head-major; host addressing, device kernels and the supports() gates
// all assume this single layout.
template <Device::Type device_type>
struct PagedCacheHeadMajorLayout : std::false_type {};

// Kunlun: the vendor paged-attention kernel writes/reads head-major offsets
// regardless of declared strides.
template <>
struct PagedCacheHeadMajorLayout<Device::Type::kKunlun> : std::true_type {};

// Whether `device_type` stores paged KV-cache pools head-major.
bool PagedCacheHeadMajorLayoutOf(Device::Type device_type);

}  // namespace infini::ops

#endif  // INFINI_OPS_PAGED_CACHE_LAYOUT_H_
