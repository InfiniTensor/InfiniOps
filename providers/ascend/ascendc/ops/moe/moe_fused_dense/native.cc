#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_moe_fused_dense(
    GM_ADDR x, GM_ADDR ids, GM_ADDR weights, GM_ADDR out, int64_t tokens,
    int64_t routes, int64_t experts, int64_t width, int64_t inner, int dtype,
    GM_ADDR w13, GM_ADDR w2, GM_ADDR bias1, GM_ADDR bias2) {
  using namespace infini_vector;
  Math math;
  float results[512], activated[512];
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t j = 0; j < width; ++j) results[j] = 0;
    for (int64_t rank = 0; rank < routes; ++rank) {
      int64_t e = get<int32_t>(ids, t * routes + rank);
      if (e < 0 || e >= experts) continue;
      float weight = get<float>(weights, t * routes + rank);
      for (int64_t i = 0; i < inner; ++i) {
        float left = 0, right = 0;
        for (int64_t j = 0; j < width; ++j) {
          float a = read(x, t * width + j, dtype);
          int64_t start = (e * 2 * inner + i) * width + j;
          left += a * read(w13, start, dtype);
          right += a * read(w13, start + inner * width, dtype);
        }
        if (bias1) {
          left += read(bias1, e * 2 * inner + i, dtype);
          right += read(bias1, e * 2 * inner + inner + i, dtype);
        }
        left = rounded(left, dtype);
        right = rounded(right, dtype);
        activated[i] = rounded(left * math.sigmoid(left) * right, dtype);
      }
      for (int64_t j = 0; j < width; ++j) {
        float sum = 0;
        for (int64_t i = 0; i < inner; ++i)
          sum += read(w2, (e * width + j) * inner + i, dtype) * activated[i];
        if (bias2) sum += read(bias2, e * width + j, dtype);
        results[j] += weight * rounded(sum, dtype);
      }
    }
    // Defer writes until every route has consumed this token, including exact input aliases.
    for (int64_t j = 0; j < width; ++j) write(out, t * width + j, dtype, results[j]);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/moe_fused_dense.h>
#include "aclrtlaunch_infini_moe_fused_dense.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::MoeFusedDense> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.hidden.size(1) <= 512 && a.w2.size(2) <= 512 &&
                        a.hidden.IsContiguous() && a.output.IsContiguous() && a.ids.IsContiguous() &&
                        a.weights.IsContiguous() && a.w13.IsContiguous() && a.w2.IsContiguous() &&
                        (!a.bias1 || a.bias1->IsContiguous()) && (!a.bias2 || a.bias2->IsContiguous()))
        ? Support::Yes() : Support::No("AscendC MoeFusedDense requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_moe_fused_dense(1, static_cast<aclrtStream>(c.stream),
        ptr(a.hidden), ptr(a.ids), ptr(a.weights), ptr(a.output), a.hidden.size(0),
        a.ids.size(1), a.w2.size(0), a.hidden.size(1), a.w2.size(2), type(a.hidden),
        ptr(a.w13), ptr(a.w2), a.bias1 ? ptr(*a.bias1) : nullptr, a.bias2 ? ptr(*a.bias2) : nullptr));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
