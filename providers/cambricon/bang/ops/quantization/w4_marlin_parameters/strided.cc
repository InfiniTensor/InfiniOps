#include "../../marlin.h"

struct BangW4MarlinParameters {
  BangArray scales, scales_out, qzeros, zeros_out;
  int count, width;
  bool single;
};
void launch_bang_w4_marlin_parameters_strided(BangW4MarlinParameters, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangW4MarlinParameters a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int target = i/a.width*a.width + layout::scale(i%a.width, a.single);
    static_cast<unsigned short *>(a.scales_out.data)[physical(a.scales_out, target)] =
        static_cast<const unsigned short *>(a.scales.data)[physical(a.scales, i)];
  }
  if (!a.qzeros.data) return;
  for (int i = taskId; i < a.count/8; i += taskDim) {
    unsigned packed = 0;
    for (int j = 0; j < 8; ++j) {
      const int source = (i/8)*64 + (i%8) + ((j%4)*2+j/4)*8;
      packed |= nibble(a.qzeros, layout::awq(source)) << (4*j);
    }
    write_id(a.zeros_out, i, int(packed));
  }
}
} // namespace
void launch_bang_w4_marlin_parameters_strided(BangW4MarlinParameters a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/w4_marlin_parameters.h>
namespace {
struct Native final : Numeric<contracts::W4MarlinParameters> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return eligible(ctx, a, v) ? Support::Yes() : Support::No("MLU W4MarlinParameters exceeds device kernel domain");
  }
  static bool eligible(const Context &ctx, const Args &a, const Attrs &v) {
    return domain(ctx, a, false) && a.scales.size(1)%64 == 0;
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    launch_bang_w4_marlin_parameters_strided({
        array_of(a.scales), array_of(a.scales_out), array_of(a.qzeros),
        array_of(a.zeros_out), int(a.scales.numel()), int(a.scales.size(1)), v.group_size < 0 || v.group_size >= v.size_k},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
