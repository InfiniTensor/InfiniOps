#ifdef INFINIOPS_ASCEND_KERNEL
#define INFINIOPS_MARLIN_FN __aicore__ inline
#include "../../../../../common/marlin/layout.h"
extern "C" __global__ __aicore__ void infini_w4_marlin_gemm(
    GM_ADDR a, GM_ADDR packed, GM_ADDR scales, GM_ADDR out, GM_ADDR zeros,
    GM_ADDR group, GM_ADDR perm, GM_ADDR bias, int m, int n, int k, int64_t stride,
    int dtype, int group_size, float alpha) {
  using namespace infini_vector;
  using namespace infini::ops::marlin;
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      float acc = 0.f;
      for (int p = 0; p < k; ++p) {
        int row = perm ? get<int32_t>(perm, p) : p;
        int g = group ? get<int32_t>(group, p) : (group_size < 0 ? 0 : p / group_size);
        unsigned q = weight(p, j, n);
        int code = (get<uint32_t>(packed, q / 8) >> (4 * (q % 8))) & 15U;
        unsigned z = g * n + zero(j);
        int zp = zeros ? int((get<uint32_t>(zeros, z / 8) >> (4 * (z % 8))) & 15U) : 8;
        float s = read(scales, g * n + scale(j, group_size < 0 || group_size >= k), dtype);
        acc += read(a, i * stride + row, dtype) * float(code - zp) * s;
      }
      float result = rounded(acc, dtype) * alpha;
      if (bias) result += read(bias, j, dtype);
      write(out, i * n + j, dtype, result);
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/w4_marlin_gemm.h>
#include "aclrtlaunch_infini_w4_marlin_gemm.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::W4MarlinGemm> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.a.strides()[1] == 1 && a.packed_weight.IsContiguous() &&
                        a.scales.IsContiguous() && a.out.IsContiguous() &&
                        (!a.zeros || a.zeros->IsContiguous()) && (!a.bias || a.bias->IsContiguous()) &&
                        (!a.perm || (a.perm->IsContiguous() && a.g_idx->IsContiguous())) &&
                        a.out.numel() <= INT32_MAX && a.scales.numel() <= INT32_MAX &&
                        a.packed_weight.numel() <= INT32_MAX / 8 && v.group_size <= INT32_MAX)
        ? Support::Yes() : Support::No("AscendC W4MarlinGemm requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_w4_marlin_gemm(1, static_cast<aclrtStream>(c.stream),
        ptr(a.a), ptr(a.packed_weight), ptr(a.scales), ptr(a.out), a.zeros ? ptr(*a.zeros) : nullptr,
        a.g_idx ? ptr(*a.g_idx) : nullptr, a.perm ? ptr(*a.perm) : nullptr,
        a.bias ? ptr(*a.bias) : nullptr, a.a.size(0), a.out.size(1), a.a.size(1),
        a.a.strides()[0], type(a.a), v.group_size, v.alpha));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
