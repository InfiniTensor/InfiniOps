#pragma once
#include "rotate.h"
#include <infini/ops/contracts/separate_table_rope.h>
namespace {
struct Positions : View {
  int bytes;
  explicit Positions(const Tensor &t) : View(t), bytes(int(t.element_size())) {}
  // Valid positions are nonnegative. Signed and unsigned encodings agree.
  __device__ Size read(Size i) const {
    if (bytes == 1) return at<unsigned char>(i);
    if (bytes == 2) return at<unsigned short>(i);
    if (bytes == 4) return at<unsigned>(i);
    return at<unsigned long long>(i);
  }
};
__global__ void rotate_tables(Floating x, Floating y, Positions ids, Floating c, Floating s, bool neox) {
  const Size width = x.sizes[x.rank - 1], heads = x.sizes[x.rank - 2];
  for (Size pair = blockIdx.x * blockDim.x + threadIdx.x; pair < x.count/2; pair += gridDim.x * blockDim.x) {
    const Size head = pair / (width/2), lane = pair % (width/2);
    const Size i = head * width + (neox ? lane : 2 * lane);
    const Size j = i + (neox ? width/2 : 1);
    const Size row = ids.read(head / heads % ids.count);
    if (row >= c.sizes[0]) continue;
    const Size pos = row * (width/2) + lane;
    if (x.storage == Floating::F64 || c.storage == Floating::F64)
      rotate_pair(x, y, i, j, phase_value(c, pos), phase_value(s, pos));
    else rotate_pair(x, y, i, j, c.read(pos), s.read(pos));
  }
}
struct Native final : Logical<contracts::SeparateTableRope> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    rotate_tables<<<blocks(a.out.numel()/2), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.input), Floating(a.out), Positions(a.positions), Floating(a.cos_table), Floating(a.sin_table), v.is_neox);
    check_launch();
  }
};
} // namespace
