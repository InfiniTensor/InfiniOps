#include "infini/ops/paged_cache_layout.h"

namespace infini::ops {

bool PagedCacheHeadMajorLayoutOf(Device::Type device_type) {
  switch (device_type) {
    case Device::Type::kKunlun:
      return PagedCacheHeadMajorLayout<Device::Type::kKunlun>::value;
    default:
      return false;
  }
}

}  // namespace infini::ops
