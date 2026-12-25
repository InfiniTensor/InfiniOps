#include "../../numeric.h"

struct BangWritePagedKv {
  BangArray key, value, slots, key_cache, value_cache;
  int tokens, kw, vw, capacity;
};
void launch_bang_write_paged_kv_strided(BangWritePagedKv, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangWritePagedKv a) {
  for (int i = taskId; i < a.tokens * (a.kw + a.vw); i += taskDim) {
    const int token = i / (a.kw + a.vw), col = i % (a.kw + a.vw);
    const int slot = read_index(a.slots, token, a.capacity);
    if (slot < 0) continue;
    const bool key = col < a.kw;
    const auto &src = key ? a.key : a.value;
    const auto &dst = key ? a.key_cache : a.value_cache;
    const int width = key ? a.kw : a.vw;
    const int d = key ? col : col - a.kw;
    const int from = physical(src, token * width + d), to = physical(dst, slot * width + d);
    if (src.type == kBangF32)
      static_cast<unsigned *>(dst.data)[to] = static_cast<const unsigned *>(src.data)[from];
    else
      static_cast<unsigned short *>(dst.data)[to] = static_cast<const unsigned short *>(src.data)[from];
  }
}
} // namespace
void launch_bang_write_paged_kv_strided(BangWritePagedKv a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/write_paged_kv.h>
namespace {
struct Native final : Numeric<contracts::WritePagedKv> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.slot_mapping.numel()) return;
    launch_bang_write_paged_kv_strided({array_of(a.key), array_of(a.value), array_of(a.slot_mapping),
        array_of(a.key_cache), array_of(a.value_cache), int(a.slot_mapping.numel()),
        int(a.key.size(1) * a.key.size(2)), int(a.value.size(1) * a.value.size(2)),
        int(a.key_cache.size(0) * a.key_cache.size(1))},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
