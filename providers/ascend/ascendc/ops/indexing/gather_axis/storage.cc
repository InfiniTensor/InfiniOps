#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_storage_gather_axis(
    GM_ADDR x, GM_ADDR ids, GM_ADDR out, int64_t count, int64_t outer,
    int64_t extent, int64_t inner, int bytes, int it) {
  using namespace infini_vector;
  for (int64_t j = 0; j < count; ++j) {
    int64_t at = index(ids, j, it);
    if (at < 0) at += extent;
    if (at < 0 || at >= extent) continue;
    for (int64_t i = 0; i < outer; ++i)
      for (int64_t k = 0; k < inner; ++k) {
        uint64_t value = load_word(x, (i * extent + at) * inner + k, bytes);
        store_word(out, (i * count + j) * inner + k, bytes, value);
      }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/gather_axis.h>
#include "aclrtlaunch_infini_storage_gather_axis.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::GatherAxis> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (auto status = active_domain(c); !status) return status;
    if (!raw_storage(a.input)) return Support::No("domain.dtype: input requires integer or FP64 storage");
    if (!all_dense({&a.input, &a.indices, &a.out}))
      return Support::No("domain.layout: requires dense tensor arguments");
    return Support::Yes();
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const auto axis = v.axis < 0 ? v.axis + int64_t(a.input.ndim()) : v.axis;
    int64_t outer = 1, inner = 1;
    for (int64_t d = 0; d < axis; ++d) outer *= a.input.size(d);
    for (int64_t d = axis + 1; d < int64_t(a.input.ndim()); ++d) inner *= a.input.size(d);
    check(aclrtlaunch_infini_storage_gather_axis(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.indices), ptr(a.out), a.indices.numel(),
        outer, a.input.size(axis), inner, a.out.element_size(), type(a.indices)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
