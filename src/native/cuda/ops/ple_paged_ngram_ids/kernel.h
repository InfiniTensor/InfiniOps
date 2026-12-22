#ifndef INFINI_OPS_CUDA_PLE_PAGED_NGRAM_IDS_KERNEL_H_
#define INFINI_OPS_CUDA_PLE_PAGED_NGRAM_IDS_KERNEL_H_

#include <cstdint>

#include "base/ple_paged_ngram_ids.h"
#include "common/generic_utils.h"
#include "native/cuda/ops/ple_paged_ngram_ids/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaPlePagedNgramIds : public PlePagedNgramIds {
 public:
  using PlePagedNgramIds::PlePagedNgramIds;

  void operator()(const Tensor ids, const Tensor history,
                  const Tensor state_indices, const Tensor multipliers,
                  const Tensor vocab_sizes, const Tensor vocab_offsets,
                  int64_t sequence, int64_t eos_token_id, int64_t ngram_size,
                  int64_t heads_per_ngram, Tensor out) const override {
    const int64_t tokens = static_cast<int64_t>(ids.numel());
    if (tokens == 0) return;
    constexpr int kBlockSize = 256;
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const unsigned grid =
        static_cast<unsigned>((tokens + kBlockSize - 1) / kBlockSize);
    PlePagedNgramIdsKernel<kBlockSize><<<grid, kBlockSize, 0, cuda_stream>>>(
        reinterpret_cast<int64_t*>(out.data()),
        reinterpret_cast<const int64_t*>(ids.data()),
        reinterpret_cast<const int64_t*>(history.data()), state_indices.data(),
        state_indices.dtype() == DataType::kInt64, history.size(0),
        reinterpret_cast<const int64_t*>(multipliers.data()),
        reinterpret_cast<const int64_t*>(vocab_sizes.data()),
        reinterpret_cast<const int64_t*>(vocab_offsets.data()), tokens,
        sequence, eos_token_id, ngram_size, heads_per_ngram);
  }
};

}  // namespace infini::ops
#endif
