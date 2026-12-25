#include "../../inference.h"

struct BangGroupedDotRmsGate {
  BangArray key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, gated, normed;
  int count;
  float eps;
};
void launch_bang_grouped_dot_rms_gate_strided(BangGroupedDotRmsGate, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangGroupedDotRmsGate a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int width = a.value.shape[1], channels = a.key.shape[1];
    const int offset = i * width, ch = offset % channels, row = offset / channels;
    float ss_k = 0, ss_q = 0;
    for (int j = 0; j < width; ++j) {
      const float k = load(a.key, offset+j), q = load(a.hidden, offset+j);
      ss_k += k*k;
      ss_q += q*q;
    }
    const float nk = 1.f / sqrtf(ss_k / width + a.eps), nq = 1.f / sqrtf(ss_q / width + a.eps);
    const auto type = a.hidden.type;
    float dot = 0;
    for (int j = 0; j < width; ++j) {
      const float k = round_storage(load(a.key, offset+j)*nk*(1.f+load(a.norm_key_w, ch+j)), type);
      const float q = round_storage(load(a.hidden, offset+j)*nq*(1.f+load(a.norm_query_w, ch+j)), type);
      dot += round_storage(k*q, type);
    }
    const float d = round_storage(round_storage(dot, type) / sqrtf(float(width)), type);
    const float magnitude = round_storage(sqrtf(fmaxf(fabsf(d), 1.e-6f)), type);
    const float g = round_storage(logistic(d < 0 ? -magnitude : (d > 0 ? magnitude : 0.f)), type);
    float ss = 0;
    for (int j = 0; j < width; ++j) {
      const float y = round_storage(load(a.value, row*width+j)*g, type);
      store(a.gated, offset+j, y);
      ss += y*y;
    }
    const float inv = 1.f / sqrtf(ss/width + a.eps);
    for (int j = 0; j < width; ++j)
      store(a.normed, offset+j, load(a.gated, offset+j)*inv*(1.f + load(a.norm_conv_w, ch+j)));
  }
}
} // namespace
void launch_bang_grouped_dot_rms_gate_strided(BangGroupedDotRmsGate a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/grouped_dot_rms_gate.h>
namespace {
struct Native final : Numeric<contracts::GroupedDotRmsGate> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU GroupedDotRmsGate exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.value.size(1) > 0;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_grouped_dot_rms_gate_strided({
        array_of(a.key), array_of(a.value), array_of(a.hidden),
        array_of(a.norm_key_w), array_of(a.norm_query_w), array_of(a.norm_conv_w),
        array_of(a.gated), array_of(a.normed), int(a.hidden.numel()/a.value.size(1)), v.eps},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
