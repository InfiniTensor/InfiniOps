#ifndef INFINI_OPS_MARS_QSA_STORE_CACHE_ROWS_KERNEL_H_
#define INFINI_OPS_MARS_QSA_STORE_CACHE_ROWS_KERNEL_H_

#include "base/qsa_store_cache_rows.h"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops {

// Slots below zero or outside the pool are padding. Valid slots must be unique.
static __global__ void QsaStoreRowsKernel(uint16_t* cache, const void* slots,
                                          const uint16_t* rows, bool wide,
                                          int64_t pages, int64_t page_size,
                                          int64_t width, int64_t page_stride,
                                          int64_t token_stride,
                                          int64_t row_stride) {
  const int64_t row = blockIdx.x;
  const int64_t slot = wide ? static_cast<const int64_t*>(slots)[row]
                            : static_cast<const int32_t*>(slots)[row];
  if (slot < 0 || slot / page_size >= pages) return;
  const auto base =
      slot / page_size * page_stride + slot % page_size * token_stride;
  for (int64_t j = threadIdx.x; j < width; j += blockDim.x)
    cache[base + j] = rows[row * row_stride + j];
}

template <>
class Operator<QsaStoreCacheRows, Device::Type::kMars>
    : public QsaStoreCacheRows {
 public:
  using QsaStoreCacheRows::QsaStoreCacheRows;
  bool capture_safe() const override { return true; }

  void operator()(Tensor cache, const Tensor slot_mapping,
                  const Tensor rows) const override {
    const auto stream =
        static_cast<Runtime<Device::Type::kMars>::Stream>(stream_);
    if ((cache.dtype() != DataType::kBFloat16 &&
         cache.dtype() != DataType::kFloat16) ||
        cache.stride(-1) != 1 || rows.stride(-1) != 1 ||
        rows.size(0) > INT_MAX || cache.stride(1) < cache.size(3) ||
        cache.stride(0) / cache.size(1) < cache.stride(1))
      throw std::invalid_argument(
          "qsa_store_cache_rows: unsupported Mars layout or dtype");
    if (!rows.size(0)) return;
    QsaStoreRowsKernel<<<rows.size(0), 128, 0, stream>>>(
        static_cast<uint16_t*>(cache.data()), slot_mapping.data(),
        static_cast<const uint16_t*>(rows.data()),
        slot_mapping.dtype() == DataType::kInt64, cache.size(0), cache.size(1),
        cache.size(3), cache.stride(0), cache.stride(1), rows.stride(0));
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_QSA_STORE_CACHE_ROWS_KERNEL_H_
