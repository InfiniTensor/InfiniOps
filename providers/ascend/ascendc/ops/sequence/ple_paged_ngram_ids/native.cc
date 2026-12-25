#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_ple_paged_ngram_ids(
    GM_ADDR ids, GM_ADDR history, GM_ADDR slots, GM_ADDR mult, GM_ADDR sizes,
    GM_ADDR offsets, GM_ADDR output, int64_t tokens, int64_t length, int64_t eos,
    int64_t width, int64_t heads, int64_t pool, int it) {
  using namespace infini_vector;
  for (int64_t t = 0; t < tokens; ++t) {
    int64_t slot = index(slots, t / length, it);
    if (slot < 0 || slot >= pool) continue;
    uint64_t mix = get<uint64_t>(ids, t) * get<uint64_t>(mult, 0);
    bool done = false;
    for (int64_t shift = 1; shift <= width; ++shift) {
      int64_t pos = t % length - shift;
      int64_t value = done ? eos : (pos >= 0 ? get<int64_t>(ids, t - shift)
                                              : get<int64_t>(history, slot * width + width + pos));
      done = value == eos;
      mix ^= uint64_t(value) * get<uint64_t>(mult, shift);
      for (int64_t j = 0; j < heads; ++j) {
        int64_t h = (shift - 1) * heads + j;
        int64_t vocab = get<int64_t>(sizes, h);
        int64_t token = -1;
        if (vocab > 0) {
          token = int64_t(mix) % vocab;
          if (token < 0) token += vocab;
          token += get<int64_t>(offsets, h);
        }
        put<int64_t>(output, t * width * heads + h, token);
      }
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/ple_paged_ngram_ids.h>
#include "aclrtlaunch_infini_ple_paged_ngram_ids.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::PlePagedNgramIds> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (true)
        ? Support::Yes() : Support::No("AscendC PlePagedNgramIds requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_ple_paged_ngram_ids(1, static_cast<aclrtStream>(c.stream),
        ptr(a.ids), ptr(a.history), ptr(a.state_indices), ptr(a.multipliers), ptr(a.vocab_sizes),
        ptr(a.vocab_offsets), ptr(a.out), a.ids.numel(), v.sequence, v.eos_token_id,
        v.ngram_size - 1, v.heads_per_ngram, a.history.size(0), type(a.state_indices)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
