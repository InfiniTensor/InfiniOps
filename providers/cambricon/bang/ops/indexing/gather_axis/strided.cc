#include "../../numeric.h"

struct BangGatherAxis {
  BangArray input, indices, out;
  int count, axis, inner, indices_count, bytes;
};
void launch_bang_gather_axis_strided(BangGatherAxis, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangGatherAxis a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int index = read_index(a.indices, i / a.inner % a.indices_count, a.axis, true);
    if (index < 0) continue;
    const int j = (i / a.inner / a.indices_count * a.axis + index) * a.inner + i % a.inner;
    const auto *src = static_cast<const unsigned char *>(a.input.data) +
        std::size_t(physical(a.input, j)) * a.bytes;
    auto *dst = static_cast<unsigned char *>(a.out.data) +
        std::size_t(physical(a.out, i)) * a.bytes;
    for (int k = 0; k < a.bytes; ++k) dst[k] = src[k];
  }
}
} // namespace
void launch_bang_gather_axis_strided(BangGatherAxis a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/gather_axis.h>
namespace {
struct Native final : Numeric<contracts::GatherAxis> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    const int axis = v.axis < 0 ? int(a.input.ndim()) + v.axis : v.axis;
    int inner = 1;
    for (int i = axis + 1; i < int(a.input.ndim()); ++i) inner *= a.input.size(i);
    launch_bang_gather_axis_strided({array_of(a.input), array_of(a.indices), array_of(a.out), int(a.out.numel()),
        int(a.input.size(axis)), inner, int(a.indices.numel()), int(a.input.element_size())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
