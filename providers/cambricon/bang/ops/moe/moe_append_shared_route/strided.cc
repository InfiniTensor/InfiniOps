#include "../../inference.h"

struct BangMoeAppendSharedRoute {
  BangArray topk_weights, topk_ids, shared_weight, out_weights, out_ids;
  int count;
  unsigned lo, hi;
  bool sigmoid;
};
void launch_bang_moe_append_shared_route_strided(BangMoeAppendSharedRoute, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangMoeAppendSharedRoute a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int width = a.out_ids.shape[1], row = i / width;
    if (i % width == width-1) {
      const float x = load(a.shared_weight, row);
      store(a.out_weights, i, a.sigmoid ? logistic(x) : x);
      if (a.out_ids.type == kBangI64) {
        auto *dst = static_cast<unsigned *>(a.out_ids.data) + 2*physical(a.out_ids, i);
        dst[0] = a.lo;
        dst[1] = a.hi;
      } else write_id(a.out_ids, i, int(a.lo));
    } else {
      copy_id(a.out_ids, i, a.topk_ids, i-row);
      store(a.out_weights, i, load(a.topk_weights, i-row));
    }
  }
}
} // namespace
void launch_bang_moe_append_shared_route_strided(BangMoeAppendSharedRoute a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/moe_append_shared_route.h>
namespace {
struct Native final : Numeric<contracts::MoeAppendSharedRoute> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU MoeAppendSharedRoute exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && (a.out_ids.dtype() == DataType::kInt64 ||
        (v.shared_expert >= INT32_MIN && v.shared_expert <= INT32_MAX));
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const std::uint64_t id = v.shared_expert < 0 ? -(v.shared_expert+1) : v.shared_expert;
    launch_bang_moe_append_shared_route_strided({
        array_of(a.topk_weights), array_of(a.topk_ids), array_of(a.shared_weight),
        array_of(a.out_weights), array_of(a.out_ids), int(a.out_ids.numel()),
        unsigned(id), unsigned(id >> 32), v.shared_expert < 0},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
