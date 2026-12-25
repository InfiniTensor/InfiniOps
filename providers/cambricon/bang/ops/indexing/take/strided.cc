#include "../../numeric.h"

struct BangTake {
  BangArray input, index, out;
  int count, length, bytes;
};
void launch_bang_take_strided(BangTake, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangTake a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int j = read_index(a.index, i, a.length, true);
    if (j < 0) continue;
    const int from = physical(a.input, j), to = physical(a.out, i);
    const auto *src = static_cast<const unsigned char *>(a.input.data) + std::size_t(from) * a.bytes;
    auto *dst = static_cast<unsigned char *>(a.out.data) + std::size_t(to) * a.bytes;
    for (int k = 0; k < a.bytes; ++k) dst[k] = src[k];
  }
}
} // namespace
void launch_bang_take_strided(BangTake a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/take.h>
namespace {
struct Native final : Numeric<contracts::Take> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    launch_bang_take_strided({array_of(a.input), array_of(a.index), array_of(a.out),
        int(a.out.numel()), int(a.input.numel()), int(a.input.element_size())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
