#ifdef INFINIOPS_ASCEND_KERNEL
#define INFINIOPS_MARLIN_FN __aicore__ inline
#include "../../../../../common/marlin/layout.h"
extern "C" __global__ __aicore__ void infini_w4_marlin_parameters(
    GM_ADDR scales, GM_ADDR dest, GM_ADDR zeros, GM_ADDR packed, int groups, int n, int single) {
  using namespace infini_vector;
  using namespace infini::ops::marlin;
  for (int g = 0; g < groups; ++g) {
    for (int j = 0; j < n; ++j)
      put<uint16_t>(dest, g * n + scale(j, single), get<uint16_t>(scales, g * n + j));
    if (!zeros) continue;
    for (int j = 0; j < n; j += 8) {
      uint32_t bits = 0;
      for (int i = 0; i < 8; ++i) {
        int origin = scale(j + i, false);
        int src = awq(origin);
        uint32_t val = get<uint32_t>(zeros, (g * n + src) / 8) >> (4 * (src % 8));
        bits |= (val & 15U) << (4 * awq(i));
      }
      put<uint32_t>(packed, (g * n + j) / 8, bits);
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/w4_marlin_parameters.h>
#include "aclrtlaunch_infini_w4_marlin_parameters.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::W4MarlinParameters> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.scales.numel() <= INT32_MAX && a.scales.IsContiguous() &&
                        a.scales_out.IsContiguous() && (!a.qzeros ||
                        (a.qzeros->IsContiguous() && a.zeros_out->IsContiguous())))
        ? Support::Yes() : Support::No("AscendC W4MarlinParameters requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_w4_marlin_parameters(1, static_cast<aclrtStream>(c.stream),
        ptr(a.scales), ptr(a.scales_out), a.qzeros ? ptr(*a.qzeros) : nullptr,
        a.zeros_out ? ptr(*a.zeros_out) : nullptr, a.scales.size(0), a.scales.size(1),
        v.group_size < 0 || v.group_size >= v.size_k));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
