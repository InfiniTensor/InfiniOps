#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_attention_paged_decode_cpu_control(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR y,
    int64_t qheads, int64_t kvheads, int64_t dk, int64_t dv, int64_t page, int dtype,
    float scale, int64_t batch, int64_t length, int p0, int p1, int p2, int p3, int p4, int p5, int p6, int p7) {
  using namespace infini_vector;
  Math math;
  float acc[1024];
  int pages[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
  int64_t begin = batch, end = batch + 1;
  {
    for (int64_t t = begin; t < end; ++t) {
      int64_t visible = length - (end - 1 - t);
      for (int64_t h = 0; h < qheads; ++h) {
        int64_t row = t * qheads + h;
        float peak = -3.40282346e38f, denom = 0;
        for (int64_t d = 0; d < dv; ++d) acc[d] = 0;
        for (int64_t i = 0; i < visible; ++i) {
          int64_t physical = pages[i / page];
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
#include <infini/ops/contracts/attention_paged_decode_cpu_control.h>
#include "aclrtlaunch_infini_attention_paged_decode_cpu_control.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::FlashPagedDecodeCpuControl> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.q.IsContiguous() && a.k_cache.IsContiguous() && a.v_cache.IsContiguous() &&
                        a.out.IsContiguous() && a.block_table.IsContiguous() && a.out.size(-1) <= 1024 &&
                        a.block_table.size(1) <= 8 && a.cache_seqlens.IsContiguous())
        ? Support::Yes() : Support::No("AscendC FlashPagedDecodeCpuControl requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const auto *lengths = static_cast<const int32_t *>(a.cache_seqlens.data());
    const auto *pages = static_cast<const int32_t *>(a.block_table.data());
    for (std::size_t batch = 0; batch < a.q.size(0); ++batch) {
      int32_t p[8]{};
      const int64_t length = lengths[batch];
      if (length <= 0 || uint64_t(length) > a.block_table.size(1) * a.k_cache.size(1) ||
          (v.logical_kv_upper_bound > 0 && length > v.logical_kv_upper_bound))
        throw std::invalid_argument("invalid paged decode length");
      for (uint64_t i = 0; i < (length - 1) / a.k_cache.size(1) + 1; ++i) {
        p[i] = pages[batch * a.block_table.size(1) + i];
        if (p[i] < 0 || uint64_t(p[i]) >= a.k_cache.size(0))
          throw std::invalid_argument("invalid paged decode page");
      }
      check(aclrtlaunch_infini_attention_paged_decode_cpu_control(1, static_cast<aclrtStream>(c.stream),
        ptr(a.q), ptr(a.k_cache), ptr(a.v_cache), ptr(a.out), a.q.size(-2), a.k_cache.size(2),
        a.q.size(-1), a.out.size(-1), a.k_cache.size(1), type(a.q),
        float(v.softmax_scale.value_or(1. / std::sqrt(double(a.q.size(-1))))), batch, length,
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]));
    } // batch
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
