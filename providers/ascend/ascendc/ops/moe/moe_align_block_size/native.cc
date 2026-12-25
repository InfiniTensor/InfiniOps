#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_moe_align_block_size(
    GM_ADDR ids, GM_ADDR map, GM_ADDR sorted, GM_ADDR experts, GM_ADDR total,
    int64_t n, int64_t maps, int64_t capacity, int64_t blocks, int64_t groups, int64_t width) {
  using namespace infini_vector;
  int64_t count = 0;
  for (int64_t e = 0; e < groups; ++e) {
    for (int64_t j = 0; j < n; ++j) {
      int32_t id = get<int32_t>(ids, j);
      if (maps) {
        if (id < 0 || id >= maps) continue;
        id = get<int32_t>(map, id);
      }
      if (id != e) continue;
      if (count % width == 0) put<int32_t>(experts, count / width, e);
      put<int32_t>(sorted, count++, j);
    }
    while (count % width != 0) put<int32_t>(sorted, count++, n);
  }
  put<int32_t>(total, 0, count);
  for (int64_t i = count / width; i < blocks; ++i) put<int32_t>(experts, i, -1);
  for (int64_t i = count; i < capacity; ++i) put<int32_t>(sorted, i, n);
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/moe_align_block_size.h>
#include "aclrtlaunch_infini_moe_align_block_size.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::MoeAlignBlockSize> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && (a.topk_ids.IsContiguous() && a.sorted_token_ids.IsContiguous() &&
                        a.experts_ids.IsContiguous() && (!a.expert_map || a.expert_map->IsContiguous()) &&
                        a.sorted_token_ids.numel() <= INT32_MAX && v.num_experts <= 1024)
        ? Support::Yes() : Support::No("AscendC MoeAlignBlockSize requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    check(aclrtlaunch_infini_moe_align_block_size(1, static_cast<aclrtStream>(c.stream),
        ptr(a.topk_ids), a.expert_map ? ptr(*a.expert_map) : nullptr, ptr(a.sorted_token_ids),
        ptr(a.experts_ids), ptr(a.num_tokens_post_pad), a.topk_ids.numel(),
        a.expert_map ? a.expert_map->numel() : 0, a.sorted_token_ids.numel(), a.experts_ids.numel(),
        v.num_experts, v.block_size));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
