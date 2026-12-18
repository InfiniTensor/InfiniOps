#ifndef INFINI_OPS_CAMBRICON_GATHER_PAGED_KV_CACHE_KERNEL_H_
#define INFINI_OPS_CAMBRICON_GATHER_PAGED_KV_CACHE_KERNEL_H_
#include "base/gather_paged_kv_cache.h"
#include "native/cambricon/common.h"
namespace infini::ops {
void CambriconGatherPagedKvCacheLaunch(
    cnrtQueue_t queue, int cores, int clusters, const Tensor& cache,
    const Tensor& block_table, int64_t start, Tensor& out,
    const std::optional<Tensor>& end_positions);
template <>
class Operator<GatherPagedKvCache, Device::Type::kCambricon>
    : public GatherPagedKvCache {
 public:
  bool capture_safe() const override { return true; }

  static bool supports(
      const Tensor cache, const Tensor block_table, int64_t start, Tensor out,
      const std::optional<Tensor> end_positions = std::nullopt) {
    if (cache.device().type() != Device::Type::kCambricon ||
        cache.device().index() < 0)
      return false;
    for (const auto& t : {cache, block_table, out})
      if (t.device() != cache.device() || !t.IsContiguous()) return false;

    if (cache.ndim() != 3 || cache.numel() == 0 || block_table.ndim() != 2 ||
        block_table.numel() == 0 || out.ndim() != 3 || out.numel() == 0 ||
        start < 0 || out.size(0) != block_table.size(0) ||
        out.size(2) != cache.size(2) || out.size(2) > 4096 ||
        cache.dtype() != DataType::kBFloat16 || out.dtype() != cache.dtype() ||
        block_table.dtype() != DataType::kInt32)
      return false;
    if (end_positions) {
      return start == 0 && end_positions->device() == cache.device() &&
             end_positions->dtype() == DataType::kInt64 &&
             end_positions->shape() == Tensor::Shape{out.size(0)} &&
             end_positions->IsContiguous() && end_positions->data();
    }
    const auto last = static_cast<uint64_t>(start) + out.size(1) - 1;
    return last / cache.size(1) < block_table.size(1);
  }
  Operator(const Tensor cache, const Tensor block_table, int64_t start,
           Tensor out, const std::optional<Tensor> end_positions = std::nullopt)
      : GatherPagedKvCache(cache, block_table, start, out, end_positions),
        device_(cache.device()) {
    CNRT_CHECK(cnrtDeviceGetAttribute(&cores_, cnrtAttrMcorePerCluster,
                                      device_.index()));
    CNRT_CHECK(cnrtDeviceGetAttribute(&clusters_, cnrtAttrClusterCount,
                                      device_.index()));
  }
  void operator()(const Tensor cache, const Tensor block_table, int64_t start,
                  Tensor out,
                  const std::optional<Tensor> end_positions) const override {
    if (cache.device() != device_ ||
        !supports(cache, block_table, start, out, end_positions))
      throw std::invalid_argument(
          "Invalid Cambricon GatherPagedKvCache arguments");
    for (const auto& t : {cache, block_table, out})
      if (!t.data())
        throw std::invalid_argument(
            "Missing Cambricon GatherPagedKvCache storage");
    CambriconGatherPagedKvCacheLaunch(static_cast<cnrtQueue_t>(stream_), cores_,
                                      clusters_, cache, block_table, start, out,
                                      end_positions);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};
}  // namespace infini::ops
#endif
