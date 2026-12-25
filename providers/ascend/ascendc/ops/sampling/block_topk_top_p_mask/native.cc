#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_block_topk_top_p_mask(
    GM_ADDR x, GM_ADDR out, int64_t tokens, int n, int k, int block, float top_p, int dtype) {
  using namespace infini_vector;
  Math math;
  float mass[256], scores[256];
  bool keep[256];
  Bits inf;
  inf.u = 0x7f800000U;
  for (int64_t r = 0; r < tokens; r += block) {
    for (int j = 0; j < n; ++j) mass[j] = 0;
    for (int i = 0; i < block; ++i) {
      int64_t offset = (r + i) * n;
      float high = -inf.f;
      for (int j = 0; j < n; ++j) {
        scores[j] = read(x, offset + j, dtype);
        if (scores[j] > high) high = scores[j];
      }
      if (high == -inf.f) continue;
      float denom = 0;
      for (int j = 0; j < n; ++j) {
        scores[j] = high == inf.f ? (scores[j] == high ? 1.f : 0.f)
                                  : scores[j] > -inf.f ? math.exp(scores[j] - high) : 0.f;
        denom += scores[j];
      }
      for (int rank = 0; rank < k; ++rank) {
        int best = 0;
        for (int j = 1; j < n; ++j) if (scores[j] > scores[best]) best = j;
        mass[best] += scores[best] / denom;
        scores[best] = -1.f;
      }
    }
    float total = 0, prefix = 0;
    for (int j = 0; j < n; ++j) { keep[j] = false; total += mass[j]; }
    for (int i = 0; i < n; ++i) {
      int best = 0;
      for (int j = 1; j < n; ++j) if (mass[j] > mass[best]) best = j;
      if (i && (top_p >= 1.f ? mass[best] <= 0.f : prefix >= top_p * total)) break;
      keep[best] = true;
      prefix += mass[best];
      mass[best] = -1.f;
    }
    for (int i = 0; i < block; ++i)
      for (int j = 0; j < n; ++j) {
        int64_t pos = (r + i) * n + j;
        write(out, pos, dtype, keep[j] ? read(x, pos, dtype) : -inf.f);
      }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/block_topk_top_p_mask.h>
#include "aclrtlaunch_infini_block_topk_top_p_mask.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::BlockTopkTopPMask> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.logits.size(1) <= 256 && v.block_size <= INT32_MAX)
        ? Support::Yes() : Support::No("AscendC BlockTopkTopPMask requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_block_topk_top_p_mask(1, static_cast<aclrtStream>(c.stream),
        ptr(a.logits), ptr(a.out), a.logits.size(0), a.logits.size(1), v.top_k, v.block_size,
        v.top_p, type(a.logits)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
