#ifndef INFINI_OPS_ASCEND_PLE_PAGED_NGRAM_IDS_KERNEL_H_
#define INFINI_OPS_ASCEND_PLE_PAGED_NGRAM_IDS_KERNEL_H_

#include <algorithm>
#include <cstdint>

#include "acl/acl.h"
#include "aclrtlaunch_qwen4_ple_ngram_ids.h"
#include "base/ple_paged_ngram_ids.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<PlePagedNgramIds, Device::Type::kAscend>
    : public PlePagedNgramIds {
 public:
  Operator(const Tensor ids, const Tensor history, const Tensor state_indices,
           const Tensor multipliers, const Tensor vocab_sizes,
           const Tensor vocab_offsets, int64_t sequence, int64_t eos_token_id,
           int64_t ngram_size, int64_t heads_per_ngram, Tensor out)
      : PlePagedNgramIds(ids, history, state_indices, multipliers, vocab_sizes,
                         vocab_offsets, sequence, eos_token_id, ngram_size,
                         heads_per_ngram, out) {}

  bool capture_safe() const override { return true; }

  void operator()(const Tensor ids, const Tensor history,
                  const Tensor state_indices, const Tensor multipliers,
                  const Tensor vocab_sizes, const Tensor vocab_offsets,
                  int64_t sequence, int64_t eos_token_id, int64_t ngram_size,
                  int64_t heads_per_ngram, Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t tokens = static_cast<int64_t>(ids.numel());
    const int64_t pool = static_cast<int64_t>(history.size(0));
    if (tokens <= 0 || sequence <= 0) return;

    const uint32_t block_dim =
        static_cast<uint32_t>(std::min<int64_t>(48, tokens));
    const int64_t ids_is_i32 = (ids.dtype() == DataType::kInt32) ? 1 : 0;
    const int64_t hist_is_i32 = (history.dtype() == DataType::kInt32) ? 1 : 0;
    const int64_t slot_is_i32 =
        (state_indices.dtype() == DataType::kInt32) ? 1 : 0;
    const int64_t meta_is_i32 =
        (multipliers.dtype() == DataType::kInt32) ? 1 : 0;

    const auto ret = aclrtlaunch_qwen4_ple_ngram_ids(
        block_dim, stream, const_cast<void*>(ids.data()),
        const_cast<void*>(history.data()),
        const_cast<void*>(state_indices.data()),
        const_cast<void*>(multipliers.data()),
        const_cast<void*>(vocab_sizes.data()),
        const_cast<void*>(vocab_offsets.data()), out.data(), tokens, pool,
        sequence, eos_token_id, ngram_size, heads_per_ngram, ids_is_i32,
        hist_is_i32, slot_is_i32, meta_is_i32);
    ascend::CheckAcl(ret, "qwen4_ple_ngram_ids execution");
  }
};

}  // namespace infini::ops

#endif
