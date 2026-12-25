#pragma once
#include "../routed_kernel.h"
#include <infini/ops/contracts/paged_ngram_hash.h>

namespace {
__global__ void ngrams(View tokens, View history, IndexView slots, View factors, View sizes,
                       View offsets, View out, Size length, int64_t eos, Size heads) {
  const Size width = history.sizes[1];
  for (Size t = worker(); t < tokens.count; t += workers()) {
    const Size slot = Size(slots.read(t / length));
    if (slot >= history.sizes[0]) continue;
    uint64_t hash = uint64_t(tokens.at<int64_t>(t)) * uint64_t(factors.at<int64_t>(0));
    bool stopped = false;
    for (Size d = 1; d <= width; ++d) {
      const int64_t token = stopped ? eos : t % length >= d
          ? tokens.at<int64_t>(t - d)
          : history.at<int64_t>(slot * width + (width - d) + t % length);
      stopped = token == eos;
      hash ^= uint64_t(token) * uint64_t(factors.at<int64_t>(d));
      for (Size h = 0; h < heads; ++h) {
        const Size col = (d - 1) * heads + h;
        const int64_t size = sizes.at<int64_t>(col);
        int64_t result = -1;
        if (size > 0) {
          int64_t r = int64_t(hash) % size;
          result = (r < 0 ? r + size : r) + offsets.at<int64_t>(col);
        }
        out.at<int64_t>(t * width * heads + col) = result;
      }
    }
  }
}
struct Native final : RoutedKernel<contracts::PagedNgramHash> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.ids.numel()) return;
    ngrams<<<blocks(a.ids.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.ids), View(a.history), IndexView(a.state_indices), View(a.multipliers),
        View(a.vocab_sizes), View(a.vocab_offsets), View(a.out), v.sequence, v.eos_token_id, v.heads_per_ngram);
    check_launch();
  }
};
} // namespace
