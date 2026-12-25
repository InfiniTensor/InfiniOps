#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_routed_swiglu_moe(
    GM_ADDR x, GM_ADDR ids, GM_ADDR weights, GM_ADDR out, int64_t tokens,
    int64_t routes, int64_t experts, int64_t width, int64_t inner, int dtype,
    GM_ADDR g0, GM_ADDR g1, GM_ADDR g2, GM_ADDR g3, GM_ADDR u0, GM_ADDR u1, GM_ADDR u2,
    GM_ADDR u3, GM_ADDR d0, GM_ADDR d1, GM_ADDR d2, GM_ADDR d3) {
  using namespace infini_vector;
  Math math;
  float results[512], activated[512];
  for (int64_t t = 0; t < tokens; ++t) {
    for (int64_t j = 0; j < width; ++j) results[j] = 0;
    for (int64_t rank = 0; rank < routes; ++rank) {
      int64_t e = get<int32_t>(ids, t * routes + rank);
      if (e < 0 || e >= experts) continue;
      float weight = get<float>(weights, t * routes + rank);
      GM_ADDR gate = e == 0 ? g0 : e == 1 ? g1 : e == 2 ? g2 : g3;
      GM_ADDR up = e == 0 ? u0 : e == 1 ? u1 : e == 2 ? u2 : u3;
      GM_ADDR down = e == 0 ? d0 : e == 1 ? d1 : e == 2 ? d2 : d3;
      for (int64_t i = 0; i < inner; ++i) {
        float left = 0, right = 0;
        for (int64_t j = 0; j < width; ++j) {
          float a = read(x, t * width + j, dtype);
          left += a * read(gate, i * width + j, dtype);
          right += a * read(up, i * width + j, dtype);
        }
        activated[i] = rounded(left * math.sigmoid(left) * right * weight, dtype);
      }
      for (int64_t j = 0; j < width; ++j) {
        float sum = 0;
        for (int64_t i = 0; i < inner; ++i)
          sum += read(down, j * inner + i, dtype) * activated[i];
        results[j] += sum;
      }
    }
    // Defer writes until every route has consumed this token, including exact input aliases.
    for (int64_t j = 0; j < width; ++j) write(out, t * width + j, dtype, results[j]);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/routed_swiglu_moe.h>
#include "aclrtlaunch_infini_routed_swiglu_moe.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::RoutedSwigluMoe> {
  static bool dense(const std::vector<Tensor> &list) {
    for (const auto &matrix : list) if (!matrix.IsContiguous()) return false;
    return true;
  }
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.gate.size() <= 4 && a.hidden.size(1) <= 512 && a.gate[0].size(0) <= 512 &&
                        a.hidden.IsContiguous() && a.output.IsContiguous() && a.ids.IsContiguous() &&
                        a.weights.IsContiguous() && dense(a.gate) && dense(a.up) && dense(a.down))
        ? Support::Yes() : Support::No("AscendC RoutedSwigluMoe requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    auto at = [](const auto &list, std::size_t i) { return i < list.size() ? ptr(list[i]) : nullptr; };
    check(aclrtlaunch_infini_routed_swiglu_moe(1, static_cast<aclrtStream>(c.stream),
        ptr(a.hidden), ptr(a.ids), ptr(a.weights), ptr(a.output), a.hidden.size(0),
        a.ids.size(1), a.gate.size(), a.hidden.size(1), a.gate[0].size(0), type(a.hidden),
        at(a.gate, 0), at(a.gate, 1), at(a.gate, 2), at(a.gate, 3),
        at(a.up, 0), at(a.up, 1), at(a.up, 2), at(a.up, 3),
        at(a.down, 0), at(a.down, 1), at(a.down, 2), at(a.down, 3)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
