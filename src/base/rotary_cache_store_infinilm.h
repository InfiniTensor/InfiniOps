#ifndef INFINI_OPS_BASE_ROTARY_CACHE_STORE_INFINILM_H_
#define INFINI_OPS_BASE_ROTARY_CACHE_STORE_INFINILM_H_
#include "operator.h"

namespace infini::ops {
// Normalize and rotate a completed DeepSeek group directly into its physical
// cache slot. Negative slots denote incomplete groups. Live slots are unique.
class RotaryCacheStoreInfinilm : public Operator<RotaryCacheStoreInfinilm> {
 public:
  RotaryCacheStoreInfinilm(const Tensor input, const Tensor weight,
                           const Tensor positions, const Tensor table,
                           const Tensor slots, float eps,
                           const int64_t page_size, Tensor cache) {
    Validate(input, weight, positions, table, slots, cache, 512,
             DataType::kBFloat16);
    if (page_size <= 0 ||
        static_cast<size_t>(page_size) > cache.size(1) / 584 ||
        cache.stride(0) % 8)
      throw std::invalid_argument("invalid MLA page layout");
  }
  RotaryCacheStoreInfinilm(const Tensor input, const Tensor weight,
                           const Tensor positions, const Tensor table,
                           const Tensor slots, float eps, Tensor cache,
                           Tensor scales) {
    Validate(input, weight, positions, table, slots, cache, 128,
             DataType::kFloat32);
    if (cache.size(1) != 128 || scales.numel() != cache.size(0) ||
        scales.dtype() != DataType::kFloat32 || !scales.IsContiguous() ||
        scales.device() != input.device())
      throw std::invalid_argument("invalid index cache layout");
  }
  virtual void operator()(const Tensor input, const Tensor weight,
                          const Tensor positions, const Tensor table,
                          const Tensor slots, float eps,
                          const int64_t page_size, Tensor cache) const = 0;
  virtual void operator()(const Tensor input, const Tensor weight,
                          const Tensor positions, const Tensor table,
                          const Tensor slots, float eps, Tensor cache,
                          Tensor scales) const = 0;

 private:
  static void Validate(const Tensor input, const Tensor weight,
                       const Tensor positions, const Tensor table,
                       const Tensor slots, const Tensor cache, size_t width,
                       DataType dtype) {
    if (input.ndim() != 2 || input.size(1) != width || input.dtype() != dtype ||
        weight.numel() != width || weight.dtype() != dtype ||
        positions.numel() != input.size(0) || slots.numel() != input.size(0) ||
        positions.dtype() != DataType::kInt64 ||
        slots.dtype() != DataType::kInt64 || table.ndim() != 2 ||
        table.size(1) != 64 || table.dtype() != DataType::kFloat32 ||
        cache.ndim() != 2 || cache.dtype() != DataType::kUInt8)
      throw std::invalid_argument("invalid rotary cache input");
    for (const auto t : {input, weight, positions, table, slots, cache})
      if (!t.IsContiguous() || t.device() != input.device())
        throw std::invalid_argument("invalid rotary cache storage");
  }
};
}  // namespace infini::ops
#endif
