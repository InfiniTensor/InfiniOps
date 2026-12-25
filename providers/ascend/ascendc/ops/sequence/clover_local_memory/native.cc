#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_clover_local_memory(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR state, GM_ADDR slots, GM_ADDR valid,
    GM_ADDR scale, GM_ADDR bias, GM_ADDR coeff, GM_ADDR out, int64_t tokens, int block,
    int64_t pool, int64_t hq, int64_t hk, int64_t hv, int dtype, int it, int st, int bt, int ct) {
  using namespace infini_vector;
  Math math;
  float query[128], score[32];
  for (int64_t t = 0; t < tokens; ++t) {
    int64_t slot = index(slots, t / block, it);
    for (int64_t h = 0; h < hv; ++h) {
      int64_t y = (t * hv + h) * 128;
      if (slot < 0 || slot >= pool || !get<int8_t>(valid, t)) {
        for (int i = 0; i < 128; ++i) write(out, y + i, dtype, 0.f);
        continue;
      }
      int64_t qr = (t * hq + h / (hv / hq)) * 128;
      float ss = 0.f;
      for (int i = 0; i < 128; ++i) {
        query[i] = read(q, qr + i, dtype);
        ss += query[i] * query[i];
      }
      float inv = 1.f / math.sqrt(ss + 1e-6f);
      for (int i = 0; i < 128; ++i) query[i] = rounded(query[i] * inv, dtype);
      int count = 0;
      int64_t start = t / block * block;
      float high = -3.40282346e38f;
      for (int j = 0; j < block; ++j) {
        if (!get<int8_t>(valid, start + j)) continue;
        ++count;
        int64_t kr = ((start + j) * hk + h / (hv / hk)) * 128;
        float ks = 0.f;
        for (int i = 0; i < 128; ++i) {
          float a = read(k, kr + i, dtype);
          ks += a * a;
        }
        float ki = 1.f / math.sqrt(ks + 1e-6f);
        float dot = 0.f;
        for (int i = 0; i < 128; ++i)
          dot += query[i] * rounded(read(k, kr + i, dtype) * ki, dtype);
        score[j] = dot * read(scale, h, st);
        if (score[j] > high) high = score[j];
      }
      float history = read(bias, h, bt) + read(coeff, h, ct) * math.log(float(count) / 32.f);
      if (history > high) high = history;
      float prior = math.exp(history - high);
      float sum = prior;
      for (int j = 0; j < block; ++j) {
        score[j] = get<int8_t>(valid, start + j) ? math.exp(score[j] - high) : 0.f;
        sum += score[j];
      }
      for (int i = 0; i < 128; ++i) {
        int64_t base = ((slot * hv + h) * 128 + i) * 128;
        float state_value = 0.f;
        for (int j = 0; j < 128; ++j)
          state_value += query[j] * rounded(get<float>(state, base + j), dtype);
        float result = state_value * (prior / sum) / math.sqrt(128.f);
        for (int j = 0; j < block; ++j)
          if (get<int8_t>(valid, start + j))
            result += rounded(score[j] / sum, dtype) * read(v, ((start + j) * hv + h) * 128 + i, dtype);
        write(out, y + i, dtype, result);
      }
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/clover_local_memory.h>
#include "aclrtlaunch_infini_clover_local_memory.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::CloverLocalMemory> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (v.block_size <= 32 && a.q.size(3) == 128 && a.v.size(3) == 128 &&
                        dense(a.q) && dense(a.k) && dense(a.v) && dense(a.state) && dense(a.out) &&
                        dense(a.logit_scale) && dense(a.history_bias) && dense(a.history_c) &&
                        dense(a.indices) && dense(a.valid))
        ? Support::Yes() : Support::No("AscendC CloverLocalMemory requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_clover_local_memory(1, static_cast<aclrtStream>(c.stream),
        ptr(a.q), ptr(a.k), ptr(a.v), ptr(a.state), ptr(a.indices), ptr(a.valid),
        ptr(a.logit_scale), ptr(a.history_bias), ptr(a.history_c), ptr(a.out), a.q.size(1), v.block_size,
        a.state.size(0), a.q.size(2), a.k.size(2), a.v.size(2), type(a.q), type(a.indices),
        type(a.logit_scale), type(a.history_bias), type(a.history_c)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
