#include "../../numeric.h"

struct StorageCopy {
  BangArray input, out;
  int count, bytes;
};
void launch_bang_copy_storage(StorageCopy, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(StorageCopy a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const auto *src = static_cast<const unsigned char *>(a.input.data)
                      + std::size_t(physical(a.input, i)) * a.bytes;
    auto *dst = static_cast<unsigned char *>(a.out.data)
                + std::size_t(physical(a.out, i)) * a.bytes;
    for (int j = 0; j < a.bytes; ++j) dst[j] = src[j];
  }
}
} // namespace
void launch_bang_copy_storage(StorageCopy a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/copy.h>
namespace {
struct Native final : Numeric<contracts::Copy> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU Copy exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && !floating(a.input);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_copy_storage({
        array_of(a.input, &a.out), array_of(a.out), int(a.out.numel()), int(a.input.element_size())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
