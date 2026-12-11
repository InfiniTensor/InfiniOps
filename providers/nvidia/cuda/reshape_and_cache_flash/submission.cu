#include "submission.h"
#include "kernel.cuh"

#include "../common/device_property.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdio>
#include <cstdlib>

namespace infini::ops::nvidia_kv_write {
namespace {

template <class T, int Block>
void launch(cudaStream_t stream, const Geometry &layout, const void *key, const void *value,
            const std::int64_t *slots, void *key_cache, void *value_cache) {
  const dim3 grid(static_cast<unsigned>(layout.heads), static_cast<unsigned>(layout.tokens));
  ReshapeAndCacheFlashKernel<T, Block><<<grid, Block, 0, stream>>>(
      static_cast<T *>(key_cache), static_cast<T *>(value_cache),
      static_cast<const T *>(key), static_cast<const T *>(value), slots,
      layout.width, layout.block, layout.key_token, layout.value_token,
      layout.key_head, layout.value_head, layout.key_cache_block, layout.value_cache_block,
      layout.key_cache_head, layout.value_cache_head, layout.key_cache_page, layout.value_cache_page);
}

template <class T>
void launch_with_limit(cudaStream_t stream, const Geometry &layout, int limit, const void *key,
                       const void *value, const std::int64_t *slots, void *kc, void *vc) {
  if (limit >= 2048)
    return launch<T, 2048>(stream, layout, key, value, slots, kc, vc);
  if (limit >= 1024)
    return launch<T, 1024>(stream, layout, key, value, slots, kc, vc);
  if (limit >= 512)
    return launch<T, 512>(stream, layout, key, value, slots, kc, vc);
  if (limit >= 256)
    return launch<T, 256>(stream, layout, key, value, slots, kc, vc);
  launch<T, 128>(stream, layout, key, value, slots, kc, vc);
}

} // namespace

void submit(cudaStream_t stream, const Geometry &layout, const void *key, const void *value,
            const std::int64_t *slots, void *kc, void *vc) {
  if (!layout.tokens)
    return;
  const int limit = QueryMaxThreadsPerBlock();
  switch (layout.dtype) {
  case DataType::kFloat32:
    return launch_with_limit<float>(stream, layout, limit, key, value, slots, kc, vc);
  case DataType::kFloat16:
    return launch_with_limit<__half>(stream, layout, limit, key, value, slots, kc, vc);
  case DataType::kBFloat16:
    return launch_with_limit<__nv_bfloat16>(stream, layout, limit, key, value, slots, kc, vc);
  default:
    std::fprintf(stderr, "dispatch error (void): value %d not supported in the context: "
                         "CudaReshapeAndCacheFlash::operator()\n", static_cast<int>(layout.dtype));
    std::abort();
  }
}
} // namespace infini::ops::nvidia_kv_write
