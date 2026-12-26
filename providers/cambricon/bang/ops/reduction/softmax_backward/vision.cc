#include "../../device.h"

namespace {
constexpr int width = 1025, batch = 16;
} // namespace

void launch_bang_softmax_backward_vision(const void *, const void *, void *, int, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
// Transfer consecutive rows in one DMA. Each transposed channel belongs
// to a single row, so no reduction crosses the short final tile boundary.
__mlu_global__ void vision(const float *dy, const float *y, float *dx, int rows) {
  constexpr int count = batch * width, bytes = count * sizeof(float);
  constexpr int capacity = (count + 31) / 32 * 32;
  const int tiles = (rows + batch - 1) / batch;
  if (__is_mpu() || taskId >= tiles) return;
  __nram__ float grads[3][capacity], probs[2][capacity], product[capacity], dot[32];
  float *g = grads[0], *next = grads[1], *prev = grads[2];
  float *p = probs[0], *other = probs[1];
  // The minimum nonempty shape has 1025 rows, more than 32 full tiles.
  const int tail = (rows - (tiles - 1) * batch) * width * sizeof(float);
  __memcpy(g, dy + taskId * count, bytes, GDRAM2NRAM);
  __memcpy(p, y + taskId * count, bytes, GDRAM2NRAM);
  for (int tile = taskId; tile < tiles; tile += taskDim) {
    if (tile + taskDim < tiles) {
      const int offset = (tile + taskDim) * count;
      const int len = tile + taskDim == tiles - 1 ? tail : bytes;
      if (len != bytes) {
        __bang_write_value(next, capacity, 0.f);
        __bang_write_value(other, capacity, 0.f);
      }
      __memcpy_async(next, dy + offset, len, GDRAM2NRAM);
      __memcpy_async(other, y + offset, len, GDRAM2NRAM);
    }
    if (tile != taskId)
      __memcpy_async(dx + (tile - taskDim) * count, prev, bytes, NRAM2GDRAM);

    // On MLU590 the pool accumulates even and odd columns separately.
    // Column 1024 belongs to the even chain before the final addition.
    __bang_mul(product, g, p, count);
    __bang_transpose(g, product, batch, width);
    __bang_sumpool(dot, g, batch, width, 1, width, 1);
    // Preserve the separately rounded products used by CNNL ACCURATE.
#pragma unroll
    for (int row = 0; row < batch; ++row)
      __bang_mul_scalar(g + row * width, p + row * width, dot[row], width);
    __bang_sub(g, product, g, count);
    __sync();
    float *free = prev;
    prev = g;
    g = next;
    next = free;
    free = p;
    p = other;
    other = free;
  }
  const int last = taskId + (tiles - taskId - 1) / taskDim * taskDim;
  __memcpy(dx + last * count, prev, last == tiles - 1 ? tail : bytes, NRAM2GDRAM);
}
} // namespace

void launch_bang_softmax_backward_vision(const void *dy, const void *y, void *dx, int rows,
                                         cnrtQueue_t queue) {
  const cnrtDim3_t grid = {32, 1, 1};
  vision<<<grid, cnrtFuncTypeBlock, queue>>>(static_cast<const float *>(dy),
      static_cast<const float *>(y), static_cast<float *>(dx), rows);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/softmax_backward.h>
namespace {
struct Vision final : sdk::Implementation<contracts::SoftmaxBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    if (ctx.device.type() != Device::Type::kCambricon || !active_queue(ctx) ||
        a.output.device() != ctx.device || a.grad_output.device() != ctx.device ||
        a.grad_input.device() != ctx.device)
      return Support::No("Vision SoftmaxBackward requires the current MLU device and queue");
    if (a.output.dtype() != DataType::kFloat32 || a.output.ndim() != 4 ||
        (v.dim != -1 && v.dim != 3) || a.output.size(2) != width || a.output.size(3) != width ||
        !a.output.IsContiguous() || !a.grad_output.IsContiguous() || !a.grad_input.IsContiguous() ||
        !a.output.numel() || a.output.numel() > INT32_MAX / sizeof(float))
      return Support::No("Vision SoftmaxBackward requires contiguous FP32 1025x1025 matrices");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    launch_bang_softmax_backward_vision(a.grad_output.data(), a.output.data(), output_of(a.grad_input),
        a.output.numel() / width, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(VARIANT, Vision)
