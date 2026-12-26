#include "../../numeric.h"

struct BangSoftmaxBackward {
  BangArray dy, y, dx;
  int rows, width, inner;
};
void launch_bang_softmax_backward_strided(BangSoftmaxBackward, cnrtQueue_t);
constexpr int dense_row_capacity = 8192;
void launch_bang_softmax_backward_bf16(const void *, const void *, void *, int, int, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
#if __BANG_ARCH__ == 592
// Each lane owns a row. Transpose the inputs so the vector instructions
// advance all rows by one column without reassociating their FP32 sums.
__mlu_func__ void ordered_rows(const bfloat16_t *dy, const bfloat16_t *y,
                               bfloat16_t *dx, int rows) {
  constexpr int lanes = 32, width = 1025, pitch = 1088;
  constexpr int elements = lanes * pitch;
  constexpr int bytes = width * sizeof(bfloat16_t), stride = pitch * sizeof(bfloat16_t);
  __nram__ float grad[elements], prob[elements], product[elements], dot[lanes];
  // The two packed buffers are dead while the FP32 product is live.
  auto *packed = reinterpret_cast<bfloat16_t *>(product);
  auto *columns = packed + elements;
  for (int row = taskId * lanes; row < rows; row += taskDim * lanes) {
    const int count = rows - row < lanes ? rows - row : lanes;
    const int offset = row * width;
    __bang_write_value(packed, elements, bfloat16_t(0.f));
    __memcpy(packed, dy + offset, bytes, GDRAM2NRAM, stride, bytes, count - 1);
    __bang_transpose(columns, packed, lanes, pitch);
    __bang_bfloat162float(grad, columns, elements);
    __memcpy(packed, y + offset, bytes, GDRAM2NRAM, stride, bytes, count - 1);
    __bang_transpose(columns, packed, lanes, pitch);
    __bang_bfloat162float(prob, columns, elements);
    __bang_mul(product, grad, prob, elements);
    __bang_write_value(dot, lanes, 0.f);
#pragma unroll 16
    for (int k = 0; k < width; ++k)
      __bang_add(dot, dot, product + k * lanes, lanes);
    __bang_cycle_sub(grad, grad, dot, elements, lanes);
    __bang_mul(grad, grad, prob, elements);
    __bang_float2bfloat16_rn(columns, grad, elements);
    __bang_transpose(packed, columns, pitch, lanes);
    __memcpy(dx + offset, packed, bytes, NRAM2GDRAM, bytes, stride, count - 1);
  }
}
#endif

// One thread processes a complete contiguous row in NRAM. Keep the
// probability, upstream gradient and dot product in FP32 until the final store.
template<bool ordered>
__mlu_global__ void dense_bf16(const bfloat16_t *dy, const bfloat16_t *y,
                               bfloat16_t *dx, int rows, int width) {
  if (__is_mpu()) return;
#if __BANG_ARCH__ == 592
  if constexpr (ordered) {
    ordered_rows(dy, y, dx, rows);
    return;
  }
#endif
  __nram__ bfloat16_t packed[dense_row_capacity];
  __nram__ float grad[dense_row_capacity], prob[dense_row_capacity], product[dense_row_capacity];
  const int padded = (width + 63) / 64 * 64;
  const int bytes = width * sizeof(bfloat16_t);
  for (int row = taskId; row < rows; row += taskDim) {
    const int offset = row * width;
    if (width != padded) __bang_write_value(reinterpret_cast<unsigned short *>(packed), padded, static_cast<unsigned short>(0));
    __memcpy(packed, dy + offset, bytes, GDRAM2NRAM);
    __bang_bfloat162float(grad, packed, padded);
    __memcpy(packed, y + offset, bytes, GDRAM2NRAM);
    __bang_bfloat162float(prob, packed, padded);
    __bang_mul(product, grad, prob, padded);
    float sum = 0.f;
    for (int k = 0; k < width; ++k) sum += product[k];
    __bang_add_scalar(grad, grad, -sum, padded);
    __bang_mul(grad, grad, prob, padded);
    __bang_float2bfloat16_rn(packed, grad, padded);
    __memcpy(dx + offset, packed, bytes, NRAM2GDRAM);
  }
}
__mlu_global__ void compute(BangSoftmaxBackward a) {
  for (int i = taskId; i < a.rows; i += taskDim) {
    const int base = i / a.inner * a.width * a.inner + i % a.inner;
    float sum = 0.f;
    for (int j = 0; j < a.width; ++j) {
      const int p = base + j * a.inner;
      sum += load(a.dy, p) * load(a.y, p);
    }
    for (int j = 0; j < a.width; ++j) {
      const int p = base + j * a.inner;
      store(a.dx, p, load(a.y, p) * (load(a.dy, p) - sum));
    }
  }
}
} // namespace
void launch_bang_softmax_backward_bf16(const void *dy, const void *y, void *dx,
                                        int rows, int width, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  auto *grad = static_cast<const bfloat16_t *>(dy);
  auto *prob = static_cast<const bfloat16_t *>(y);
  auto *out = static_cast<bfloat16_t *>(dx);
  if (width == 1025 && rows >= 1024)
    dense_bf16<true><<<grid, cnrtFuncTypeUnion1, queue>>>(grad, prob, out, rows, width);
  else
    dense_bf16<false><<<grid, cnrtFuncTypeUnion1, queue>>>(grad, prob, out, rows, width);
  check_bang_launch();
}
void launch_bang_softmax_backward_strided(BangSoftmaxBackward a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/softmax_backward.h>
namespace {
struct Native final : Numeric<contracts::SoftmaxBackward> {
  static bool dense_rows(const Args &a, const Attrs &v) {
    return a.output.dtype() == DataType::kBFloat16 && a.output.numel() &&
           a.output.numel() <= INT32_MAX / 2 && a.output.size(-1) <= dense_row_capacity &&
           (v.dim == -1 || v.dim == static_cast<int64_t>(a.output.ndim()) - 1) &&
           a.output.IsContiguous() && a.grad_output.IsContiguous() && a.grad_input.IsContiguous();
  }
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (dense_rows(a, v) && active_queue(ctx) && a.output.device() == ctx.device &&
        a.grad_input.device() == ctx.device && a.grad_output.device() == ctx.device)
      return Support::Yes();
    if (a.output.dtype() == DataType::kFloat32) return Support::No("requires reduced precision");
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.output.numel()) return;
    if (dense_rows(a, v)) {
      const auto width = static_cast<int>(a.output.size(-1));
      launch_bang_softmax_backward_bf16(a.grad_output.data(), a.output.data(), output_of(a.grad_input),
          static_cast<int>(a.output.numel() / width), width, static_cast<cnrtQueue_t>(ctx.stream));
      return;
    }
    const int axis = v.dim < 0 ? int(a.output.ndim()) + v.dim : v.dim;
    const int width = a.output.size(axis);
    int inner = 1;
    for (int i = axis + 1; i < int(a.output.ndim()); ++i) inner *= a.output.size(i);
    launch_bang_softmax_backward_strided({array_of(a.grad_output), array_of(a.output), array_of(a.grad_input),
        int(a.output.numel()) / width, width, inner},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
