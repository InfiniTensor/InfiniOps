#ifndef INFINI_OPS_LINKED_TORCH_KUNLUN_CACHE_LAYOUT_H_
#define INFINI_OPS_LINKED_TORCH_KUNLUN_CACHE_LAYOUT_H_

#include <cstdint>

#include "operator.h"

namespace infini::ops::kunlun_layout {

// Kunlun's vendor cache kernels address blocks as [head, page, dim] without
// stride arguments, so the tensor must be a dense head-major (HND) view.
inline bool HeadMajorDenseCache(const Tensor& cache) {
  return cache.ndim() == 4 && cache.stride(3) == 1 &&
         cache.stride(2) == cache.size(1) * cache.size(3) &&
         cache.stride(1) == cache.size(3) &&
         cache.stride(0) == cache.size(1) * cache.size(2) * cache.size(3);
}

// Dense [tokens, heads, dim] rows, used to decide when fused-QKV views need
// an on-device compaction before being passed to vendor kernels.
inline bool DenseRows3D(const Tensor& tensor) {
  return tensor.ndim() == 3 &&
         tensor.stride(0) ==
             static_cast<int64_t>(tensor.size(1) * tensor.size(2)) &&
         tensor.stride(1) == static_cast<int64_t>(tensor.size(2)) &&
         tensor.stride(2) == 1;
}

// The packed 8-byte kernels load rows as 64-bit words; an unaligned base
// pointer from an element-offset QKV split would fault the device.
inline bool WordAligned(const Tensor& tensor) {
  return (reinterpret_cast<uintptr_t>(tensor.data()) & 0x7) == 0;
}

}  // namespace infini::ops::kunlun_layout

#endif  // INFINI_OPS_LINKED_TORCH_KUNLUN_CACHE_LAYOUT_H_
