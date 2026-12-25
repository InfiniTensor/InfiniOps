#pragma once
#include "routed_kernel.h"
#include <infini/ops/contracts/sharded_embedding.h>

namespace {
// Pass a bounded table by value. For >128 shards, later batches overwrite
// only hits from their own resident range.
struct ShardBatch {
  const void *data[128];
};
__global__ void gather_shards(View ids, ShardBatch shards, Floating out, Size width,
                              Size rows, Size first, Size base, Size n) {
  for (Size i = worker(); i < out.count; i += workers()) {
    const int64_t id = ids.at<int64_t>(i / width);
    const Size shard = Size(id) / rows;
    if (id < 0 || shard < first || shard - first < base || shard - first - base >= n) {
      if (!base) out.write(i, 0);
      continue;
    }
    const auto *src = shards.data[shard - first - base];
    const Size offset = Size(id) % rows * width + i % width;
    if (out.storage == Floating::F32) out.at<float>(i) = static_cast<const float *>(src)[offset];
    else out.at<uint16_t>(i) = static_cast<const uint16_t *>(src)[offset];
  }
}
struct Native final : RoutedKernel<contracts::ShardedEmbedding> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    for (Size start = 0; start < a.shards.size(); start += 128) {
      ShardBatch batch{};
      Size count = std::min<Size>(128, a.shards.size() - start);
      for (Size i = 0; i < count; ++i) batch.data[i] = a.shards[start + i].data();
      gather_shards<<<blocks(a.out.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
          View(a.ids), batch, Floating(a.out), a.shards.front().size(1),
          v.rows_per_shard, v.first_shard, start, count);
      check_launch();
    }
  }
};
} // namespace
