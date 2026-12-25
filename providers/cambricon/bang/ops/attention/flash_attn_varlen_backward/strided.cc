#include "../../inference.h"

struct BangFlashAttnVarlenBackward {
  BangArray q, k, v, cu_seqlens_q, cu_seqlens_k, out, softmax_lse, grad_out, dq, dk, dv;
  int queries, keys, groups, heads, width, batches;
  int left, right;
  bool causal;
  float scale;
};
void launch_bang_flash_attn_varlen_backward_strided(BangFlashAttnVarlenBackward, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangFlashAttnVarlenBackward a) {
  // Each task owns one complete gradient row. Computing the two products
  // separately avoids atomics when several query heads share a key head.
  __nram__ float grad[256], dv[256];
  const int ratio = a.heads / a.groups;
  for (int b = 0; b < a.batches; ++b) {
    const int qb = integer(a.cu_seqlens_q, b), qe = integer(a.cu_seqlens_q, b+1);
    const int kb = integer(a.cu_seqlens_k, b), ke = integer(a.cu_seqlens_k, b+1);
    if (qb < 0 || qe < qb || qe > a.queries || kb < 0 || ke < kb || ke > a.keys) continue;
    const int qn = (qe-qb)*a.heads;
    for (int i = taskId; i < qn+(ke-kb)*a.groups; i += taskDim) {
      const bool query = i < qn;
      const int row = query ? qb+i/a.heads : kb+(i-qn)/a.groups;
      const int head = query ? i%a.heads : (i-qn)%a.groups;
      const int lanes = query ? ke-kb : (qe-qb)*ratio;
      for (int j = 0; j < a.width; ++j) grad[j] = dv[j] = 0.f;
      for (int j = 0; j < lanes; ++j) {
        const int q = query ? row : qb+j/ratio;
        const int k = query ? kb+j : row;
        const int h = query ? head : head*ratio+j%ratio;
        const int delta = (k-ke)-(q-qe);
        if ((a.causal && delta > 0) || (a.left >= 0 && delta < -a.left) ||
            (a.right >= 0 && delta > a.right)) continue;
        const int iq = (q*a.heads+h)*a.width;
        const int ik = (k*a.groups+h/ratio)*a.width;
        float score = 0, dp = 0;
        for (int d = 0; d < a.width; ++d) {
          score += load(a.q, iq+d)*load(a.k, ik+d);
          dp += load(a.grad_out, iq+d)*(load(a.v, ik+d) - load(a.out, iq+d));
        }
        const float probability = expf(score*a.scale-load(a.softmax_lse, h*a.queries+q));
        const float ds = probability*dp*a.scale;
        for (int d = 0; d < a.width; ++d) {
          grad[d] += ds*(query ? load(a.k, ik+d) : load(a.q, iq+d));
          if (!query) dv[d] += probability*load(a.grad_out, iq+d);
        }
      }
      const int start = (row*(query ? a.heads : a.groups)+head)*a.width;
      for (int d = 0; d < a.width; ++d) {
        if (query) store(a.dq, start+d, grad[d]);
        else {
          store(a.dk, start+d, grad[d]);
          store(a.dv, start+d, dv[d]);
        }
      }
    }
  }
}
} // namespace
void launch_bang_flash_attn_varlen_backward_strided(BangFlashAttnVarlenBackward a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/flash_attn_varlen_backward.h>
namespace {
struct Native final : Numeric<contracts::FlashAttnVarlenBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU FlashAttnVarlenBackward exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.q.size(2) <= 256 && a.q.size(2) > 0 &&
           v.window_size.size() == 2 && v.window_size[0] <= INT32_MAX && v.window_size[1] <= INT32_MAX &&
           a.q.size(0) <= 4096 && a.k.size(0) <= 4096;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_flash_attn_varlen_backward_strided({
        array_of(a.q), array_of(a.k), array_of(a.v),
        array_of(a.cu_seqlens_q), array_of(a.cu_seqlens_k), array_of(a.out),
        array_of(a.softmax_lse), array_of(a.grad_out), array_of(a.dq),
        array_of(a.dk), array_of(a.dv), int(a.q.size(0)), int(a.k.size(0)), int(a.k.size(1)), int(a.q.size(1)),
        int(a.q.size(2)), int(a.cu_seqlens_q.numel()-1),
        int(v.window_size[0]), int(v.window_size[1]), v.causal,
        float(v.softmax_scale.value_or(1./std::sqrt(double(a.q.size(2)))))},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
