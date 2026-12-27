#ifndef INFINI_OPS_BASE_MLA_CACHE_STORE_INFINILM_H_
#define INFINI_OPS_BASE_MLA_CACHE_STORE_INFINILM_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {
// MODEL1: BF16 input[T,512], I64 physical slots[T], U8 cache[pages,stride].
// Each page stores page_size*576 value bytes followed by page_size*8 scales:
// seven E8M0 scales for 64-element E4M3 NoPE groups and one zero pad byte.
// The final 64 RoPE elements retain BF16 bits. Invalid slots skip writes;
// valid write slots are unique. Page padding and unwritten slots are retained.
class MlaCacheStoreInfinilm : public Operator<MlaCacheStoreInfinilm> {
 public:
  MlaCacheStoreInfinilm(const Tensor input, const Tensor slots,
                        const int64_t page_size, Tensor cache) {
    assert(input.ndim() == 2 && input.size(1) == 512);
    assert(slots.shape() == Tensor::Shape{input.size(0)});
    assert(page_size > 0 && cache.ndim() == 2);
    assert(cache.size(1) >= page_size * 584 && cache.stride(0) % 8 == 0);
    assert(input.device() == cache.device() &&
           slots.device() == cache.device());
  }
  MlaCacheStoreInfinilm(const std::vector<Tensor> inputs,
                        const std::vector<Tensor> slot_lists,
                        const std::vector<int64_t> page_sizes,
                        std::vector<Tensor> caches) {
    assert(inputs.size() == slot_lists.size() &&
           inputs.size() == caches.size());
    assert(inputs.size() == page_sizes.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
      assert(inputs[i].ndim() == 2 && inputs[i].size(1) == 512);
      assert(slot_lists[i].shape() == Tensor::Shape{inputs[i].size(0)});
      assert(page_sizes[i] > 0 && caches[i].ndim() == 2);
      assert(caches[i].size(1) >= page_sizes[i] * 584 &&
             caches[i].stride(0) % 8 == 0);
      assert(inputs[i].dtype() == DataType::kBFloat16);
      assert(slot_lists[i].dtype() == DataType::kInt64 &&
             caches[i].dtype() == DataType::kUInt8);
      for (const auto t : {inputs[i], slot_lists[i], caches[i]})
        assert(t.IsContiguous() && t.device() == inputs.front().device());
    }
  }
  virtual void operator()(const Tensor input, const Tensor slots,
                          const int64_t page_size, Tensor cache) const = 0;
  virtual void operator()(const std::vector<Tensor> inputs,
                          const std::vector<Tensor> slot_lists,
                          const std::vector<int64_t> page_sizes,
                          std::vector<Tensor> caches) const = 0;
};
}  // namespace infini::ops
#endif
