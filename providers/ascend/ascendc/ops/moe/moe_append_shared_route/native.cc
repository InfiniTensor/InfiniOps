#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_moe_append_shared_route(
    GM_ADDR weights, GM_ADDR ids, GM_ADDR shared, GM_ADDR out, GM_ADDR routes,
    int64_t rows, int64_t width, int64_t expert, int it, int st) {
  using namespace infini_vector;
  Math math;
  for (int64_t i = 0; i < rows; ++i) {
    int64_t offset = i * (width + 1);
    for (int64_t j = 0; j < width; ++j) {
      put<float>(out, offset + j, get<float>(weights, i * width + j));
      write_index(routes, offset + j, it, index(ids, i * width + j, it));
    }
    float value = read(shared, i, st);
    put<float>(out, offset + width, expert < 0 ? math.sigmoid(value) : value);
    write_index(routes, offset + width, it, expert < 0 ? -(expert + 1) : expert);
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/moe_append_shared_route.h>
#include "aclrtlaunch_infini_moe_append_shared_route.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::MoeAppendSharedRoute> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (true)
        ? Support::Yes() : Support::No("AscendC MoeAppendSharedRoute requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_moe_append_shared_route(1, static_cast<aclrtStream>(c.stream),
        ptr(a.topk_weights), ptr(a.topk_ids), ptr(a.shared_weight), ptr(a.out_weights), ptr(a.out_ids),
        a.topk_ids.size(0), a.topk_ids.size(1), v.shared_expert, type(a.topk_ids), type(a.shared_weight)));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
