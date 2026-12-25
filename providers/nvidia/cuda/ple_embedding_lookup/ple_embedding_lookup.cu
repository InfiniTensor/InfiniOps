#include <infini/ops/contracts/ple_embedding_lookup.h>
#include "../common/direct_launch.cuh"
#include "kernel.cuh"

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia;
using namespace infini::ops::nvidia::direct_launch;
using namespace infini::ops::nvidia::ple_embedding_lookup;
using Op = contracts::PleEmbeddingLookup;

struct Launcher {
  static Support supports(const Op::Args &a, const Op::Attrs &) {
    if (a.shards.size() > std::extent_v<decltype(PleShardViews::data)> || a.ids.numel() > size_t(INT32_MAX)*256)
      return Support::No("PleEmbeddingLookup exceeds the supported CUDA layout or launch limits");
    return Support::Yes();
  }
  static size_t bytes(const Op::Args &) {
    return 0;
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &c, void *) {
    if (!a.ids.numel()) return;
    PleShardViews shards{};
    for (size_t i = 0; i < a.shards.size(); ++i) shards.data[i] = a.shards[i].data();
    dispatch(a.out.dtype(), [&](auto tag) {
      using T = decltype(tag);
      PleEmbeddingLookupKernel<T, 256><<<(a.ids.numel()+255)/256, 256, 0, stream>>>(
          out<T>(a.out), in<int64_t>(a.ids), shards, c.rows_per_shard, c.first_shard,
          a.shards.size(), a.ids.numel(), a.out.size(1) / a.ids.size(1));
    });
  }
};

struct nvidia_cuda_ple_embedding_lookup final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_ple_embedding_lookup::publish(sdk::Registry &registry) {
  install<Op, Launcher>(registry, "nvidia.cuda.ple_embedding_lookup");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_ple_embedding_lookup)
