#ifndef INFINI_OPS_MOORE_MLA_CACHE_STORE_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_MLA_CACHE_STORE_INFINILM_KERNEL_H_

#include "base/mla_cache_store_infinilm.h"
#include "native/cuda/moore/mla_cache.cuh"

namespace infini::ops {
template <>
class Operator<MlaCacheStoreInfinilm, Device::Type::kMoore>
    : public MlaCacheStoreInfinilm {
 public:
  static bool supports(const Tensor input, const Tensor slots, const int64_t,
                       const Tensor cache) {
    return input.dtype() == DataType::kBFloat16 &&
           slots.dtype() == DataType::kInt64 &&
           cache.dtype() == DataType::kUInt8 && input.IsContiguous() &&
           slots.IsContiguous() && cache.IsContiguous();
  }

  bool capture_safe() const override { return true; }

  Operator(const std::vector<Tensor> inputs, const std::vector<Tensor> slots,
           const std::vector<int64_t> page_sizes, std::vector<Tensor> caches)
      : MlaCacheStoreInfinilm(inputs, slots, page_sizes, caches) {}

  Operator(const Tensor input, const Tensor slots, const int64_t page_size,
           Tensor cache)
      : MlaCacheStoreInfinilm(input, slots, page_size, cache) {
    assert(supports(input, slots, page_size, cache));
  }

  void operator()(const Tensor input, const Tensor slots,
                  const int64_t page_size, Tensor cache) const override {
    if (!slots.numel()) return;
    moore_mla_cache_detail::
        Store<<<slots.size(0), 256, 0, static_cast<musaStream_t>(stream_)>>>(
            static_cast<const __mt_bfloat16*>(input.data()),
            static_cast<const int64_t*>(slots.data()), cache.size(0), page_size,
            cache.stride(0), static_cast<uint8_t*>(cache.data()));
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess &&
           "Moore MlaCacheStoreInfinilm launch failed.");
  }
  void operator()(const std::vector<Tensor> inputs,
                  const std::vector<Tensor> slots,
                  const std::vector<int64_t> page_sizes,
                  std::vector<Tensor> caches) const override {
    for (size_t begin = 0; begin < inputs.size(); begin += 64) {
      moore_mla_cache_detail::Stores stores{};
      const auto count = std::min<size_t>(64, inputs.size() - begin);
      size_t tokens = 0;
      for (size_t i = 0; i < count; ++i) {
        const auto j = begin + i;
        stores.requests[i] = {
            static_cast<const __mt_bfloat16*>(inputs[j].data()),
            static_cast<const int64_t*>(slots[j].data()),
            static_cast<uint8_t*>(caches[j].data()),
            inputs[j].size(0),
            caches[j].size(0),
            static_cast<size_t>(page_sizes[j]),
            static_cast<size_t>(caches[j].stride(0))};
        tokens = std::max(tokens, inputs[j].size(0));
      }
      if (tokens)
        moore_mla_cache_detail::StoreMany<<<
            dim3(tokens, count), 256, 0, static_cast<musaStream_t>(stream_)>>>(
            stores);
    }
    const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};
}  // namespace infini::ops
#endif
