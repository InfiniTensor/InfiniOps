#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_moe_fused_gate(
    GM_ADDR weights, GM_ADDR ids, GM_ADDR x, GM_ADDR bias, int64_t rows, int n,
    int k, int groups, int selected_groups, int shared, float scale, int apply, int dtype) {
  using namespace infini_vector;
  Math math;
  float prob[256], score[256], mass[128];
  int selected[256];
  bool keep[128];
  int width = n / groups;
  for (int64_t row = 0; row < rows; ++row) {
    for (int g = 0; g < groups; ++g) {
      float hi = -3.40282346e38f, lo = hi;
      for (int j = g * width; j < (g + 1) * width; ++j) {
        prob[j] = math.sigmoid(read(x, row * n + j, dtype));
        score[j] = prob[j] + get<float>(bias, j);
        if (score[j] > hi) { lo = hi; hi = score[j]; }
        else if (score[j] > lo) lo = score[j];
      }
      mass[g] = hi + lo;
      keep[g] = false;
    }
    for (int i = 0; i < selected_groups; ++i) {
      int best = -1;
      for (int g = 0; g < groups; ++g)
        if (!keep[g] && (best < 0 || mass[g] > mass[best])) best = g;
      keep[best] = true;
    }
    float sum = 0;
    for (int r = 0; r < k - shared; ++r) {
      int best = -1;
      for (int j = 0; j < n; ++j)
        if (keep[j / width] && prob[j] >= 0.f && (best < 0 || score[j] > score[best])) best = j;
      selected[r] = best;
      put<float>(weights, row * k + r, prob[best]);
      sum += prob[best];
      prob[best] = -1.f;
    }
    for (int r = 0; r < k; ++r) {
      bool extra = r >= k - shared;
      float w = extra ? 1.f / scale : get<float>(weights, row * k + r) / sum;
      put<float>(weights, row * k + r, apply ? w * scale : w);
      put<int32_t>(ids, row * k + r, extra ? n + r - k + shared : selected[r]);
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/moe_fused_gate.h>
#include "aclrtlaunch_infini_moe_fused_gate.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::MoeFusedGate> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.input.size(1) <= 256 && a.input.IsContiguous() && a.bias.IsContiguous() &&
                        a.weights.IsContiguous() && a.indices.IsContiguous())
        ? Support::Yes() : Support::No("AscendC MoeFusedGate requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_moe_fused_gate(1, static_cast<aclrtStream>(c.stream),
        ptr(a.weights), ptr(a.indices), ptr(a.input), ptr(a.bias), a.input.size(0),
        a.input.size(1), a.weights.size(1), v.groups, v.selected_groups, v.shared,
        v.scale, v.apply_scale, type(a.input)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
