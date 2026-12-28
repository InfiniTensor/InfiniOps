#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_flash_attn_varlen_func(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out, GM_ADDR lengths, GM_ADDR queries,
    GM_ADDR pages, int64_t columns, int64_t page, int64_t batch, int64_t tokens,
    int64_t hq, int64_t hk, int64_t width, float scale, int64_t left, int64_t right, int causal) {
  using namespace infini_vector;
  Math math;
  for (int64_t b = 0; b < batch; ++b) {
    int64_t begin = get<int32_t>(queries, b), end = get<int32_t>(queries, b + 1);
    int64_t start = get<int32_t>(lengths, b), length = get<int32_t>(lengths, b + 1) - start;
    for (int64_t t = begin; t < end; ++t)
      for (int64_t h = 0; h < hq; ++h)
        attention_row(math, q, k, v, out, pages, b * columns, page, start, length,
                      length - (end - t), t * hq + h, h / (hq / hk), hk, width,
                      scale, left, right, causal);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include "aclrtlaunch_infini_storage_flash_attn_varlen_func.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::FlashAttnVarlenFunc> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (a.q.dtype() != DataType::kFloat32) return Support::No("domain.dtype: q requires FP32");
    if (a.q.size(-1) > 256) return Support::No("domain.shape: head width exceeds 256");
    if (a.alibi_slopes) return Support::No("domain.optional: alibi_slopes must be absent");
    if (a.softmax_lse) return Support::No("domain.optional: softmax_lse must be absent");
    if (a.block_table) return Support::No("domain.optional: block_table must be absent");
    if (!all_dense({&a.q, &a.k, &a.v, &a.out, &a.cu_seqlens_q, &a.cu_seqlens_k}))
      return Support::No("domain.layout: requires dense tensor arguments");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_flash_attn_varlen_func(1, static_cast<aclrtStream>(c.stream),
        ptr(a.q), ptr(a.k), ptr(a.v), ptr(a.out),
        ptr(a.cu_seqlens_k), ptr(a.cu_seqlens_q), nullptr, 0, 1, a.cu_seqlens_q.numel() - 1, 0,
        a.q.size(-2), a.k.size(-2), a.q.size(-1),
        float(v.softmax_scale.value_or(1. / std::sqrt(double(a.q.size(-1))))),
        v.window_size[0], v.window_size[1], v.causal));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
