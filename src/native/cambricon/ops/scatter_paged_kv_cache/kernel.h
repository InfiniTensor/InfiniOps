#ifndef INFINI_OPS_CAMBRICON_SCATTER_PAGED_KV_CACHE_KERNEL_H_
#define INFINI_OPS_CAMBRICON_SCATTER_PAGED_KV_CACHE_KERNEL_H_
#include "base/scatter_paged_kv_cache.h"
#include "native/cambricon/common.h"
namespace infini::ops {
void CambriconScatterPagedKvCacheLaunch(cnrtQueue_t queue, int cores,
                                        int clusters, const Tensor& input,
                                        const Tensor& slots, Tensor& cache);
template <>
class Operator<ScatterPagedKvCache, Device::Type::kCambricon>
    : public ScatterPagedKvCache {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor input, const Tensor slots, Tensor cache) {
    if (input.device().type() != Device::Type::kCambricon ||
        input.device().index() < 0)
      return false;
    for (const auto& t : {input, slots, cache})
      if (t.device() != input.device() || !t.IsContiguous()) return false;

    return input.ndim() == 2 && cache.ndim() == 3 && slots.ndim() == 1 &&
           input.numel() > 0 && cache.numel() > 0 &&
           input.size(0) == slots.size(0) && input.size(1) == cache.size(2) &&
           input.size(1) <= 4096 && input.dtype() == DataType::kBFloat16 &&
           cache.dtype() == input.dtype() &&
           (slots.dtype() == DataType::kInt64 ||
            slots.dtype() == DataType::kInt32);
  }
  Operator(const Tensor input, const Tensor slots, Tensor cache)
      : ScatterPagedKvCache(input, slots, cache), device_(input.device()) {
    CNRT_CHECK(cnrtDeviceGetAttribute(&cores_, cnrtAttrMcorePerCluster,
                                      device_.index()));
    CNRT_CHECK(cnrtDeviceGetAttribute(&clusters_, cnrtAttrClusterCount,
                                      device_.index()));
  }
  void operator()(const Tensor input, const Tensor slots,
                  Tensor cache) const override {
    if (input.device() != device_ || !supports(input, slots, cache))
      throw std::invalid_argument(
          "Invalid Cambricon ScatterPagedKvCache arguments");
    for (const auto& t : {input, slots, cache})
      if (!t.data())
        throw std::invalid_argument(
            "Missing Cambricon ScatterPagedKvCache storage");
    CambriconScatterPagedKvCacheLaunch(static_cast<cnrtQueue_t>(stream_),
                                       cores_, clusters_, input, slots, cache);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};
}  // namespace infini::ops
#endif
