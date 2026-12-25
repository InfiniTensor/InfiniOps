#include "../../numeric.h"

struct BangTril {
  BangArray input, out;
  int count, rows, cols, diagonal, bytes;
};
void launch_bang_tril_strided(BangTril, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangTril a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int delta = i % a.cols - i / a.cols % a.rows;
    const auto *src = static_cast<const unsigned char *>(a.input.data)
                      + std::size_t(physical(a.input, i)) * a.bytes;
    auto *dst = static_cast<unsigned char *>(a.out.data)
                + std::size_t(physical(a.out, i)) * a.bytes;
    for (int k = 0; k < a.bytes; ++k) dst[k] = delta <= a.diagonal ? src[k] : 0;
  }
}
} // namespace
void launch_bang_tril_strided(BangTril a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/tril.h>
namespace {
struct Native final : Numeric<contracts::Tril> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (v.diagonal < INT32_MIN || v.diagonal > INT32_MAX || a.input.dtype() == DataType::kFloat32)
      return Support::No("non-FP32 triangles with int32 diagonal only");
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    launch_bang_tril_strided({array_of(a.input), array_of(a.out), int(a.out.numel()),
        int(a.out.size(-2)), int(a.out.size(-1)), int(v.diagonal), int(a.input.element_size())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
