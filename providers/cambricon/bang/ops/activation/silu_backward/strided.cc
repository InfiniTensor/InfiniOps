#include "../../numeric.h"

struct BangSiluBackward {
  BangArray x, y, out;
  int count;
};
void launch_bang_silu_backward_strided(BangSiluBackward, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
// A channel block fits in NRAM even with a transposed upstream gradient.
// Pad only the local vectors, never the global reads or writes.
__mlu_global__ void cropped(BangSiluBackward a, int col, int width) {
  if (__is_mpu()) return;
  using BF = __bang_bfloat16;
  constexpr int group = 32, capacity = group * 512;
  __nram__ BF packed[capacity], columns[capacity];
  __nram__ float x[capacity], s[capacity], grad[capacity];
  const int rows = a.x.shape[1];
  const int pitch = (width + 63) / 64 * 64;
  const int n = group * pitch;
  const int bytes = width * sizeof(BF), stride = pitch * sizeof(BF);
  const auto *input = static_cast<const BF *>(a.x.data) + col;
  const auto *dy = static_cast<const BF *>(a.y.data) + col * a.y.stride[2];
  auto *out = static_cast<BF *>(a.out.data) + col;
  for (int row = taskId * group; row < rows; row += taskDim * group) {
    const int count = rows - row < group ? rows - row : group;
    __bang_write_value(reinterpret_cast<int *>(packed), n / 2, 0);
    __memcpy(packed, input + row * a.x.stride[1], bytes, GDRAM2NRAM,
             stride, a.x.stride[1] * sizeof(BF), count - 1);
    __bang_bfloat162float(x, packed, n);
    if (a.y.stride[2] == 1) {
      __memcpy(packed, dy + row * a.y.stride[1], bytes, GDRAM2NRAM,
               stride, a.y.stride[1] * sizeof(BF), count - 1);
    } else {
      __bang_write_value(reinterpret_cast<int *>(columns), n / 2, 0);
      __memcpy(columns, dy + row, count * sizeof(BF), GDRAM2NRAM,
               group * sizeof(BF), a.y.stride[2] * sizeof(BF), width - 1);
      __bang_transpose(packed, columns, pitch, group);
    }
    __bang_bfloat162float(grad, packed, n);
    __bang_mul_scalar(s, x, -1.f, n);
    __cn_vector_exp_f32(n, s, s);
    __bang_add_scalar(s, s, 1.f, n);
    __bang_div(s, 1.f, s, n);
    // Round dy * sigmoid before the final factor, as in compute.
    __bang_mul(grad, grad, s, n);
    __bang_sub_scalar(s, 1.f, s, n);
    __bang_mul(x, x, s, n);
    __bang_add_scalar(x, x, 1.f, n);
    __bang_mul(grad, grad, x, n);
    __bang_float2bfloat16_rn(packed, grad, n);
    // pack_bf16 canonicalizes NaNs to 0x7fc0. The hardware conversion
    // alone produces 0x7f81. Preserve both signs of zero and infinity.
    auto *bits = reinterpret_cast<unsigned short *>(packed);
    auto *mask = reinterpret_cast<unsigned short *>(columns);
    auto *delta = reinterpret_cast<unsigned short *>(s);
    __bang_band_scalar(mask, bits, static_cast<unsigned short>(0x7fff), n);
    __bang_gt_scalar(mask, mask, static_cast<unsigned short>(0x7f80), n);
    __bang_bxor_scalar(delta, bits, static_cast<unsigned short>(0x7fc0), n);
    __bang_mul(delta, delta, mask, n);
    __bang_bxor(bits, bits, delta, n);
    __memcpy(out + row * a.out.stride[1], packed, bytes, NRAM2GDRAM,
             a.out.stride[1] * sizeof(BF), stride, count - 1);
  }
}

__mlu_global__ void compute(BangSiluBackward a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const float x = load(a.x, i);
    const float sigmoid = 1.f / (1.f + expf(-x));
    store(a.out, i, load(a.y, i) * sigmoid * (1.f + x * (1.f - sigmoid)));
  }
}
} // namespace
void launch_bang_silu_backward_strided(BangSiluBackward a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  const auto &x = a.x;
  const auto &dy = a.y;
  if (x.type == kBangBF16 && x.rank == 3 && x.shape[0] == 1 && x.shape[1] >= 32 &&
      x.shape[2] >= 64 && x.shape[2] <= 1024 && x.stride[2] == 1 &&
      x.stride[1] > x.shape[2] && a.out.stride[2] == 1 && a.out.stride[1] == x.shape[2] &&
      ((dy.stride[2] == 1 && dy.stride[1] >= x.shape[2]) ||
       (dy.stride[1] == 1 && dy.stride[2] >= x.shape[1]))) {
    // Each tile has at most 512 columns after local padding. Offset dy
    // by its column stride so the transpose still reads only live rows.
    const int width = x.shape[2];
    const int tile = width <= 512 ? width : (width + 1) / 2;
    for (int col = 0; col < width; col += tile) {
      const int n = width - col < tile ? width - col : tile;
      cropped<<<grid, cnrtFuncTypeUnion1, queue>>>(a, col, n);
      check_bang_launch();
    }
    return;
  }
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/silu_backward.h>
namespace {
struct Native final : Numeric<contracts::SiluBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (a.input.dtype() != DataType::kFloat16 && a.input.dtype() != DataType::kBFloat16)
      return Support::No("requires reduced-precision storage");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.grad_input.numel()) return;
    launch_bang_silu_backward_strided({array_of(a.input, &a.grad_input), array_of(a.grad_output, &a.grad_input),
        array_of(a.grad_input), int(a.grad_input.numel())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
