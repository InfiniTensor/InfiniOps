#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_paged_causal_prefill(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR y,
    int64_t qheads, int64_t kvheads, int64_t dk, int64_t dv, int64_t page, int dtype,
    float scale, int64_t requests, GM_ADDR pages, int64_t columns, GM_ADDR lengths, GM_ADDR queries) {
  using namespace infini_vector;
  Math math;
  float acc[1024];
  for (int64_t batch = 0; batch < requests; ++batch) {
    int64_t begin = get<int32_t>(queries, batch), end = get<int32_t>(queries, batch + 1);
    int64_t length = get<int32_t>(lengths, batch + 1) - get<int32_t>(lengths, batch);
    for (int64_t t = begin; t < end; ++t) {
      int64_t visible = length - (end - 1 - t);
      for (int64_t h = 0; h < qheads; ++h) {
        int64_t row = t * qheads + h;
        float peak = -3.40282346e38f, denom = 0;
        for (int64_t d = 0; d < dv; ++d) acc[d] = 0;
        for (int64_t i = 0; i < visible; ++i) {
          int64_t physical = get<int32_t>(pages, batch * columns + i / page);
          int64_t src = (physical * page + i % page) * kvheads + h / (qheads / kvheads);
          float score = 0;
          for (int64_t d = 0; d < dk; ++d)
            score += read(q, row * dk + d, dtype) * read(k, src * dk + d, dtype);
          score *= scale;
          float next = peak > score ? peak : score;
          float alpha = i == 0 ? 0.f : math.exp(peak - next);
          float beta = math.exp(score - next);
          denom = denom * alpha + beta;
          for (int64_t d = 0; d < dv; ++d)
            acc[d] = acc[d] * alpha + beta * read(v, src * dv + d, dtype);
          peak = next;
        }
        for (int64_t d = 0; d < dv; ++d)
          write(y, row * dv + d, dtype, visible > 0 ? acc[d] / denom : 0.f);
      }
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/paged_causal_prefill.h>
#include "aclrtlaunch_infini_paged_causal_prefill.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::PagedCausalPrefill> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.q.IsContiguous() && a.k.IsContiguous() && a.v.IsContiguous() &&
                        a.out.IsContiguous() && a.block_table.IsContiguous() && a.out.size(-1) <= 1024 &&
                        a.cu_seqlens_k.IsContiguous() && a.cu_seqlens_q.IsContiguous())
        ? Support::Yes() : Support::No("AscendC PagedCausalPrefill requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_paged_causal_prefill(1, static_cast<aclrtStream>(c.stream),
        ptr(a.q), ptr(a.k), ptr(a.v), ptr(a.out), a.q.size(-2), a.k.size(2),
        a.q.size(-1), a.out.size(-1), a.k.size(1), type(a.q),
        float(v.softmax_scale.value_or(1. / std::sqrt(double(a.q.size(-1))))), a.block_table.size(0),
        ptr(a.block_table), a.block_table.size(1), ptr(a.cu_seqlens_k), ptr(a.cu_seqlens_q)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
