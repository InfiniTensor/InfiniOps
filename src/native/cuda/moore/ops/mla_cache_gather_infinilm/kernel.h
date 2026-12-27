#ifndef INFINI_OPS_MOORE_MLA_CACHE_GATHER_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_MLA_CACHE_GATHER_INFINILM_KERNEL_H_

#include "base/mla_cache_gather_infinilm.h"
#include "native/cuda/moore/mla_cache.cuh"

namespace infini::ops {
template <>
class Operator<MlaCacheGatherInfinilm, Device::Type::kMoore>
    : public MlaCacheGatherInfinilm {
 public:
  static bool supports(const Tensor cache, const Tensor slots, const int64_t,
                       const Tensor out) {
    return cache.dtype() == DataType::kUInt8 &&
           slots.dtype() == DataType::kInt64 &&
           out.dtype() == DataType::kBFloat16 && cache.IsContiguous() &&
           slots.IsContiguous() && out.IsContiguous();
  }

  Operator(const Tensor cache, const Tensor slots, const int64_t page_size,
           Tensor out)
      : MlaCacheGatherInfinilm(cache, slots, page_size, out) {
    assert(supports(cache, slots, page_size, out));
  }

  void operator()(const Tensor cache, const Tensor slots,
                  const int64_t page_size, Tensor out) const override {
    if (!slots.numel()) return;
    moore_mla_cache_detail::
        Gather<<<slots.size(0), 256, 0, static_cast<musaStream_t>(stream_)>>>(
            static_cast<const uint8_t*>(cache.data()),
            static_cast<const int64_t*>(slots.data()), cache.size(0), page_size,
            cache.stride(0), static_cast<__mt_bfloat16*>(out.data()));
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess &&
           "Moore MlaCacheGatherInfinilm launch failed.");
  }
};
}  // namespace infini::ops
#endif
