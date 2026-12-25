#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_block_history_attention(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR state, GM_ADDR slots, GM_ADDR valid,
    GM_ADDR scale, GM_ADDR bias, GM_ADDR coeff, GM_ADDR out, int64_t tokens, int block,
    int dk, int64_t dv, float reference_count, int64_t pool, int64_t hq, int64_t hk, int64_t hv, int dtype, int it, int st, int bt, int ct) {
  using namespace infini_vector;
  Math math;
  float query[256], score[128];
  for (int64_t t = 0; t < tokens; ++t) {
    int64_t slot = index(slots, t / block, it);
    for (int64_t h = 0; h < hv; ++h) {
      int64_t y = (t * hv + h) * dv;
      if (slot < 0 || slot >= pool || !get<int8_t>(valid, t)) {
        for (int64_t i = 0; i < dv; ++i) write(out, y + i, dtype, 0.f);
        continue;
      }
      int64_t qr = (t * hq + h / (hv / hq)) * dk;
      float ss = 0.f;
      for (int i = 0; i < dk; ++i) {
        query[i] = read(q, qr + i, dtype);
        ss += query[i] * query[i];
      }
      float inv = 1.f / math.sqrt(ss + 1e-6f);
      for (int i = 0; i < dk; ++i) query[i] = rounded(query[i] * inv, dtype);
      int count = 0;
      int64_t start = t / block * block;
      float high = -3.40282346e38f;
      for (int j = 0; j < block; ++j) {
        if (!get<int8_t>(valid, start + j)) continue;
        ++count;
        int64_t kr = ((start + j) * hk + h / (hv / hk)) * dk;
        float ks = 0.f;
        for (int i = 0; i < dk; ++i) {
          float a = read(k, kr + i, dtype);
          ks += a * a;
        }
        float ki = 1.f / math.sqrt(ks + 1e-6f);
        float dot = 0.f;
        for (int i = 0; i < dk; ++i)
          dot += query[i] * rounded(read(k, kr + i, dtype) * ki, dtype);
        score[j] = dot * read(scale, h, st);
        if (score[j] > high) high = score[j];
      }
      float history = read(bias, h, bt) + read(coeff, h, ct) * math.log(float(count) / reference_count);
      if (history > high) high = history;
      float prior = math.exp(history - high);
      float sum = prior;
      for (int j = 0; j < block; ++j) {
        score[j] = get<int8_t>(valid, start + j) ? math.exp(score[j] - high) : 0.f;
        sum += score[j];
      }
      for (int64_t i = 0; i < dv; ++i) {
        int64_t base = ((slot * hv + h) * dv + i) * dk;
        float state_value = 0.f;
        for (int j = 0; j < dk; ++j)
          state_value += query[j] * rounded(get<float>(state, base + j), dtype);
        float result = state_value * (prior / sum) / math.sqrt(float(dk));
        for (int j = 0; j < block; ++j)
          if (get<int8_t>(valid, start + j))
            result += rounded(score[j] / sum, dtype) * read(v, ((start + j) * hv + h) * dv + i, dtype);
        write(out, y + i, dtype, result);
      }
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/block_history_attention.h>
#include "aclrtlaunch_infini_block_history_attention.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::BlockHistoryAttention> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (v.block_size <= 128 && a.q.size(3) <= 256 &&
                        dense(a.q) && dense(a.k) && dense(a.v) && dense(a.state) && dense(a.out) &&
                        dense(a.logit_scale) && dense(a.history_bias) && dense(a.history_scale) &&
                        dense(a.indices) && dense(a.valid))
        ? Support::Yes() : Support::No("AscendC BlockHistoryAttention requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_block_history_attention(1, static_cast<aclrtStream>(c.stream),
        ptr(a.q), ptr(a.k), ptr(a.v), ptr(a.state), ptr(a.indices), ptr(a.valid),
        ptr(a.logit_scale), ptr(a.history_bias), ptr(a.history_scale), ptr(a.out), a.q.size(1), v.block_size,
        a.q.size(3), a.v.size(3), float(v.reference_count), a.state.size(0), a.q.size(2), a.k.size(2), a.v.size(2), type(a.q), type(a.indices),
        type(a.logit_scale), type(a.history_bias), type(a.history_scale)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
