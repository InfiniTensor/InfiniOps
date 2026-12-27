#ifndef INFINI_OPS_MOORE_ROTARY_CACHE_STORE_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_ROTARY_CACHE_STORE_INFINILM_KERNEL_H_
#include "base/rotary_cache_store_infinilm.h"
#include "native/cuda/moore/mla_cache.cuh"
#include "native/cuda/moore/ops/block_quant/group.cuh"
#include "native/cuda/moore/ops/rms_norm_rotary_infinilm/kernel.cuh"

namespace infini::ops {
namespace moore_rotary_cache_detail {
template <typename T, int Dim, int Threads>
__global__ void NormalizeStore(const T* input, const T* weight,
                               const int64_t* positions, const float* table,
                               const int64_t* slots, float eps, size_t pages,
                               size_t page_size, size_t stride, uint8_t* cache,
                               float* scales) {
  const int64_t slot = slots[blockIdx.x];
  if (slot < 0 || static_cast<size_t>(slot) >= pages * page_size) return;
  __shared__ __align__(16) __mt_bfloat16 row[Dim];
  moore_rms_norm_rotary_detail::NormalizeRow<T, Dim, Threads>(
      input, weight, positions, table, 64, eps, row);
  __syncthreads();
  if constexpr (Dim == 128) {
    if (threadIdx.x < 32)
      moore_block_quant_detail::QuantizeGroup<__mt_bfloat16, 128>(
          row, cache + slot * 128, scales + slot, 1, 0);
  } else {
    if (threadIdx.x < 256)
      moore_mla_cache_detail::StoreRow(row, slots + blockIdx.x, pages,
                                       page_size, stride, cache, 0);
  }
}
}  // namespace moore_rotary_cache_detail
template <>
class Operator<RotaryCacheStoreInfinilm, Device::Type::kMoore>
    : public RotaryCacheStoreInfinilm {
 public:
  using RotaryCacheStoreInfinilm::RotaryCacheStoreInfinilm;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor input, const Tensor weight,
                  const Tensor positions, const Tensor table,
                  const Tensor slots, float eps, const int64_t page_size,
                  Tensor cache) const override {
    if (input.size(0) < 64)
      Launch<__mt_bfloat16, 512, 512>(input, weight, positions, table, slots,
                                      eps, page_size, cache, nullptr);
    else
      Launch<__mt_bfloat16, 512, 256>(input, weight, positions, table, slots,
                                      eps, page_size, cache, nullptr);
  }
  void operator()(const Tensor input, const Tensor weight,
                  const Tensor positions, const Tensor table,
                  const Tensor slots, float eps, Tensor cache,
                  Tensor scales) const override {
    Launch<float, 128, 128>(input, weight, positions, table, slots, eps, 1,
                            cache, static_cast<float*>(scales.data()));
  }

 private:
  template <typename T, int Dim, int Threads>
  void Launch(const Tensor input, const Tensor weight, const Tensor positions,
              const Tensor table, const Tensor slots, float eps,
              size_t page_size, Tensor cache, float* scales) const {
    if (!input.size(0)) return;
    moore_rotary_cache_detail::NormalizeStore<T, Dim, Threads>
        <<<input.size(0), Threads, 0, static_cast<musaStream_t>(stream_)>>>(
            static_cast<const T*>(input.data()),
            static_cast<const T*>(weight.data()),
            static_cast<const int64_t*>(positions.data()),
            static_cast<const float*>(table.data()),
            static_cast<const int64_t*>(slots.data()), eps, cache.size(0),
            page_size, cache.stride(0), static_cast<uint8_t*>(cache.data()),
            scales);
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};
}  // namespace infini::ops
#endif
