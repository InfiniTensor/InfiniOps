#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_flash_attn_varlen_backward(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR queries, GM_ADDR keys, GM_ADDR out,
    GM_ADDR lse, GM_ADDR grad, GM_ADDR dq, GM_ADDR dk, GM_ADDR dv, int64_t batch,
    int64_t tokens, int64_t hq, int64_t hk, int64_t width, float scale,
    int64_t left, int64_t right, int causal) {
  using namespace infini_vector;
  Math math;
  float first[256], second[256];
  for (int64_t b = 0; b < batch; ++b) {
    int64_t qb = get<int32_t>(queries, b), qe = get<int32_t>(queries, b + 1);
    int64_t kb = get<int32_t>(keys, b), ke = get<int32_t>(keys, b + 1);
    int64_t group = hq / hk;
    // Two traversals accumulate each complete Q or K/V gradient in FP32
    // before converting it once, including contributions from shared heads.
    for (int pass = 0; pass < 2; ++pass) {
      int64_t begin = pass ? kb * hk : qb * hq;
      int64_t end = pass ? ke * hk : qe * hq;
      for (int64_t row = begin; row < end; ++row) {
        for (int64_t d = 0; d < width; ++d) first[d] = second[d] = 0.f;
        int64_t n = pass ? (qe - qb) * group : ke - kb;
        for (int64_t i = 0; i < n; ++i) {
          int64_t qi = pass ? (qb + i / group) * hq + (row % hk) * group + i % group : row;
          int64_t ki = pass ? row : (kb + i) * hk + (row % hq) / group;
          if (!inside_window(ki / hk - ke - (qi / hq - qe), left, right, causal)) continue;
          float dot = 0, slope = 0;
          for (int64_t d = 0; d < width; ++d) {
            dot += read(q, qi * width + d, 1) * read(k, ki * width + d, 1);
            slope += read(grad, qi * width + d, 1) *
                     (read(v, ki * width + d, 1) - read(out, qi * width + d, 1));
          }
          float p = math.exp(dot * scale - get<float>(lse, (qi % hq) * tokens + qi / hq));
          float coeff = p * slope * scale;
          for (int64_t d = 0; d < width; ++d) {
            if (pass) {
              first[d] += coeff * read(q, qi * width + d, 1);
              second[d] += p * read(grad, qi * width + d, 1);
            } else first[d] += coeff * read(k, ki * width + d, 1);
          }
        }
        for (int64_t d = 0; d < width; ++d) {
          write(pass ? dk : dq, row * width + d, 1, first[d]);
          if (pass) write(dv, row * width + d, 1, second[d]);
        }
      }
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/flash_attn_varlen_backward.h>
#include "aclrtlaunch_infini_storage_flash_attn_varlen_backward.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::FlashAttnVarlenBackward> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (a.q.dtype() != DataType::kFloat16) return Support::No("domain.dtype: q requires FP16");
    if (a.q.size(-1) > 256) return Support::No("domain.shape: head width exceeds 256");
    if (!all_dense({&a.q, &a.k, &a.v, &a.cu_seqlens_q, &a.cu_seqlens_k,
                                   &a.out, &a.softmax_lse, &a.grad_out, &a.dq, &a.dk, &a.dv}))
      return Support::No("domain.layout: requires dense tensor arguments");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_storage_flash_attn_varlen_backward(1, static_cast<aclrtStream>(c.stream),
        ptr(a.q), ptr(a.k), ptr(a.v), ptr(a.cu_seqlens_q), ptr(a.cu_seqlens_k), ptr(a.out),
        ptr(a.softmax_lse), ptr(a.grad_out), ptr(a.dq), ptr(a.dk), ptr(a.dv),
        a.cu_seqlens_q.numel() - 1, a.q.size(0), a.q.size(1), a.k.size(1), a.q.size(2),
        float(v.softmax_scale.value_or(1. / std::sqrt(double(a.q.size(2))))),
        v.window_size[0], v.window_size[1], v.causal));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
