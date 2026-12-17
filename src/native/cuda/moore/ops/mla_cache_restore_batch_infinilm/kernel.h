#ifndef INFINI_OPS_MOORE_MLA_CACHE_RESTORE_BATCH_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_MLA_CACHE_RESTORE_BATCH_INFINILM_KERNEL_H_

#include <musa_runtime.h>

#include "base/mla_cache_restore_batch_infinilm.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<MlaCacheRestoreBatchInfinilm, Device::Type::kMoore>
    : public MlaCacheRestoreBatchInfinilm {
 public:
  using MlaCacheRestoreBatchInfinilm::MlaCacheRestoreBatchInfinilm;
  void operator()(const std::vector<Tensor> saved,
                  const std::vector<Tensor> accepted,
                  const std::vector<int64_t> starts,
                  const std::vector<int64_t> lengths, const int64_t window,
                  const int64_t page_size,
                  std::vector<Tensor> caches) const override {
    for (size_t begin = 0; begin < saved.size(); begin += 64) {
      moore_mla_cache_restore_batch_infinilm_detail::Batch batch{};
      const auto count = std::min<size_t>(64, saved.size() - begin);
      int64_t length = 0;
      for (size_t i = 0; i < count; ++i) {
        const auto j = begin + i;
        batch.caches[i] = {static_cast<const uint8_t*>(saved[j].data()),
                           static_cast<const int64_t*>(accepted[j].data()),
                           static_cast<uint8_t*>(caches[j].data()),
                           starts[j],
                           lengths[j],
                           static_cast<size_t>(caches[j].stride(0))};
        length = std::max(length, lengths[j]);
      }
      if (length)
        moore_mla_cache_restore_batch_infinilm_detail::Restore<<<
            dim3(length, count), 256, 0, static_cast<musaStream_t>(stream_)>>>(
            batch, window, page_size);
    }
    const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};
}  // namespace infini::ops
#endif
