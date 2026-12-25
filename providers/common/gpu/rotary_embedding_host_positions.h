#pragma once
#include "rotate.h"
#include <infini/ops/contracts/rotary_embedding_host_positions.h>
namespace {
// Capture a small batch by value so the asynchronous launch never retains
// the caller's vector or requires pageable host-to-device staging.
struct Positions { Size rows[128]; };
__global__ void rotate_rows(Floating q, Floating k, Floating table, Positions ids, Size first, Size rows) {
  const Size width = table.sizes[1], pairs = (q.sizes[1] + k.sizes[1]) / 2;
  for (Size p = blockIdx.x * blockDim.x + threadIdx.x; p < rows * pairs; p += gridDim.x * blockDim.x) {
    const Size row = p / pairs, pair = p % pairs;
    const bool query = pair < q.sizes[1]/2;
    const Floating x = query ? q : k;
    const Size col = query ? pair : pair - q.sizes[1]/2, lane = col % (width / 2);
    const Size i = (first + row) * x.sizes[1] + (col - lane) * 2 + lane;
    const Size pos = ids.rows[row] * width + lane;
    rotate_pair(x, x, i, i + width/2, table.read(pos), table.read(pos + width/2));
  }
}
struct Native final : Logical<contracts::RotaryEmbeddingHostPositions> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    for (Size r = 0; r < v.positions.size(); r += 128) {
      Positions ids{};
      const Size count = std::min<Size>(128, v.positions.size() - r);
      std::copy_n(v.positions.data() + r, count, ids.rows);
      rotate_rows<<<blocks(count * (a.query.size(1) + a.key.size(1)) / 2), 256, 0,
                    static_cast<Stream>(ctx.stream)>>>(
          Floating(a.query), Floating(a.key), Floating(a.cos_sin_cache), ids, r, count);
      check_launch();
    }
  }
};
} // namespace
