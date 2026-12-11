#include "submission.h"

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/ops/rotary_embedding/kernel.cuh"

#include <cstdio>
#include <cstdlib>

namespace infini::ops::nvidia_rotary {
namespace {
using cuda_style::RotaryGeometry;
constexpr auto device = Device::Type::kNvidia;

[[noreturn]] void unsupported_dtype(DataType dtype) {
  std::fprintf(stderr, "dispatch error (void): value %d not supported in the context: "
                       "CudaRotaryEmbedding::operator()\n", static_cast<int>(dtype));
  std::abort();
}

template <class T, class Cache, bool IsNeox>
void launch(cudaStream_t stream, const RotaryGeometry &layout, const std::int64_t *positions,
            T *query, T *key, const Cache *cache) {
  RotaryEmbeddingKernel<device, T, Cache, IsNeox>
      <<<static_cast<std::uint32_t>(layout.token_count), 256, 0, stream>>>(
          positions, query, key, cache, layout.cache_row_stride,
          layout.query.token_stride, layout.key.token_stride,
          layout.query.head_stride, layout.key.head_stride, layout.query.count,
          layout.key.count, layout.width, layout.offset, layout.inverse);
}

template <class T, class Cache>
void launch_order(cudaStream_t stream, const RotaryGeometry &layout, const std::int64_t *positions,
                  void *query, void *key, const void *cache) {
  auto *q = static_cast<T *>(query);
  auto *k = static_cast<T *>(key);
  const auto *coefficients = static_cast<const Cache *>(cache);
  if (layout.is_neox)
    launch<T, Cache, true>(stream, layout, positions, q, k, coefficients);
  else
    launch<T, Cache, false>(stream, layout, positions, q, k, coefficients);
}

template <class T>
void launch_cache_type(cudaStream_t stream, const RotaryGeometry &layout, DataType dtype,
                       const std::int64_t *positions, void *query, void *key, const void *cache) {
  switch (dtype) {
  case DataType::kFloat32:
    return launch_order<T, float>(stream, layout, positions, query, key, cache);
  case DataType::kFloat16:
    return launch_order<T, __half>(stream, layout, positions, query, key, cache);
  case DataType::kBFloat16:
    return launch_order<T, __nv_bfloat16>(stream, layout, positions, query, key, cache);
  default:
    unsupported_dtype(dtype);
  }
}
} // namespace

void submit(cudaStream_t stream, const RotaryGeometry &layout, DataType query_dtype,
            DataType cache_dtype, const std::int64_t *positions, void *query, void *key,
            const void *cache) {
  if (!layout.token_count)
    return;
  switch (query_dtype) {
  case DataType::kFloat32:
    return launch_cache_type<float>(stream, layout, cache_dtype, positions, query, key, cache);
  case DataType::kFloat16:
    return launch_cache_type<__half>(stream, layout, cache_dtype, positions, query, key, cache);
  case DataType::kBFloat16:
    return launch_cache_type<__nv_bfloat16>(stream, layout, cache_dtype, positions, query, key, cache);
  default:
    unsupported_dtype(query_dtype);
  }
}
} // namespace infini::ops::nvidia_rotary
