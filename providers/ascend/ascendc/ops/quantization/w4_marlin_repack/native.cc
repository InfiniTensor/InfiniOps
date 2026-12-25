#ifdef INFINIOPS_ASCEND_KERNEL
#define INFINIOPS_MARLIN_FN __aicore__ inline
#include "../../../../../common/marlin/layout.h"
extern "C" __global__ __aicore__ void infini_w4_marlin_repack(
    GM_ADDR q, GM_ADDR out, GM_ADDR perm, int k, int n, int scheme) {
  using namespace infini_vector;
  // Assemble one packed word per store. Invert the tile address to avoid
  // read-modify-write and preserve the high nibble even when bit 31 is set.
  using namespace infini::ops::marlin;
  for (int word = 0; word < k * n / 8; ++word) {
    int tile = word / 128;
    int base_k = (tile / (n / 64)) * 16 + 2 * ((word / 4) % 4);
    int base_n = (tile % (n / 64)) * 64 + (word / 16) % 8 + (word % 4) * 16;
    uint32_t bits = 0;
    for (int lane = 0; lane < 8; ++lane) {
      int row = base_k + (lane / 4) + (lane % 2) * 8;
      int col = base_n + ((lane / 2) % 2) * 8;
      if (perm) row = get<int32_t>(perm, row);
      int src = scheme ? (row / 8 * n + col) * 8 + row % 8 : row * n + awq(col);
      bits |= ((get<uint32_t>(q, src / 8) >> (4 * (src % 8))) & 15U) << (4 * lane);
    }
    put<uint32_t>(out, word, bits);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/w4_marlin_repack.h>
#include "aclrtlaunch_infini_w4_marlin_repack.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::W4MarlinRepack> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.out.numel() <= INT32_MAX / 8 && a.out.IsContiguous() &&
                        a.qweight.IsContiguous() && (!a.perm || a.perm->IsContiguous()))
        ? Support::Yes() : Support::No("AscendC W4MarlinRepack requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_w4_marlin_repack(1, static_cast<aclrtStream>(c.stream),
        ptr(a.qweight), ptr(a.out), a.perm ? ptr(*a.perm) : nullptr,
        a.out.size(0) * 16, a.out.size(1) / 2, v.scheme));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
