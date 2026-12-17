#ifndef INFINI_OPS_BASE_MLA_CACHE_RESTORE_BATCH_INFINILM_H_
#define INFINI_OPS_BASE_MLA_CACHE_RESTORE_BATCH_INFINILM_H_

#include "operator.h"

namespace infini::ops {
// Independent MODEL1 caches retain accepted slots and restore rejected slots.
class MlaCacheRestoreBatchInfinilm
    : public Operator<MlaCacheRestoreBatchInfinilm> {
 public:
  MlaCacheRestoreBatchInfinilm(const std::vector<Tensor> saved,
                               const std::vector<Tensor> accepted,
                               const std::vector<int64_t> starts,
                               const std::vector<int64_t> lengths,
                               const int64_t window, const int64_t page_size,
                               std::vector<Tensor> caches) {
    assert(saved.size() == caches.size() && saved.size() == accepted.size());
    assert(saved.size() == starts.size() && saved.size() == lengths.size());
    assert(window > 0 && page_size > 0);
    for (size_t i = 0; i < saved.size(); ++i) {
      assert(saved[i].shape() == caches[i].shape() && saved[i].ndim() == 2);
      assert(saved[i].dtype() == DataType::kUInt8 &&
             caches[i].dtype() == DataType::kUInt8);
      assert(accepted[i].dtype() == DataType::kInt64 &&
             accepted[i].numel() == 1);
      assert(starts[i] >= 0 && lengths[i] >= 0 && lengths[i] <= window);
      for (const auto t : {saved[i], accepted[i], caches[i]})
        assert(t.IsContiguous() && t.device() == caches.front().device());
    }
  }
  virtual void operator()(const std::vector<Tensor> saved,
                          const std::vector<Tensor> accepted,
                          const std::vector<int64_t> starts,
                          const std::vector<int64_t> lengths,
                          const int64_t window, const int64_t page_size,
                          std::vector<Tensor> caches) const = 0;
};
}  // namespace infini::ops
#endif
