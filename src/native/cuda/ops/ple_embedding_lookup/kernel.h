#ifndef INFINI_OPS_CUDA_PLE_EMBEDDING_LOOKUP_KERNEL_H_
#define INFINI_OPS_CUDA_PLE_EMBEDDING_LOOKUP_KERNEL_H_

#include <cstdint>

#include "base/ple_embedding_lookup.h"
#include "common/contract.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/ple_embedding_lookup/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaPleEmbeddingLookup : public PleEmbeddingLookup {
 public:
  using PleEmbeddingLookup::PleEmbeddingLookup;

  void operator()(const Tensor ids, const std::vector<Tensor> shards,
                  int64_t rows_per_shard, int64_t first_shard,
                  Tensor out) const override {
    const int64_t pairs = static_cast<int64_t>(ids.numel());
    const int64_t num_shards = static_cast<int64_t>(shards.size());
    PleShardViews views{};
    if (shards.size() > sizeof(views.data) / sizeof(views.data[0])) {
      INFINI_OPS_INVALID(
          "CUDA PleEmbeddingLookup supports up to 128 local shards");
    }
    for (size_t i = 0; i < shards.size(); ++i) views.data[i] = shards[i].data();
    if (pairs == 0) return;
    const int64_t head_dim = static_cast<int64_t>(out.size(1) / ids.size(1));
    int block_size = RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
    DispatchFunc<AllFloatTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(out.dtype()), block_size}, [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);
          auto cuda_stream =
              static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
          const unsigned grid =
              static_cast<unsigned>((pairs + kBlockSize - 1) / kBlockSize);
          PleEmbeddingLookupKernel<T, kBlockSize>
              <<<grid, kBlockSize, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const int64_t*>(ids.data()), views,
                  rows_per_shard, first_shard, num_shards, pairs, head_dim);
        });
  }
};

}  // namespace infini::ops
#endif
