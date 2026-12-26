#include "../../device.h"

namespace {
constexpr int width = 1025, batch = 20;
} // namespace

void launch_bang_softmax_backward_vision(const void *, const void *, void *, int, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
// Keep a full tile in NRAM. Only complete tiles are admitted by supports().
__mlu_global__ void vision(const float *dy, const float *y, float *dx, int tiles) {
  constexpr int pitch = 1056, n = batch * pitch, count = batch * width;
  constexpr int bytes = width * sizeof(float), stride = pitch * sizeof(float);
  if (__is_mpu() || taskId >= tiles) return;
  __nram__ float grads[3][n], probs[2][n], product[n], dot[32];
  float *g = grads[0], *next = grads[1], *prev = grads[2];
  float *p = probs[0], *other = probs[1];
  __memcpy(g, dy + taskId * count, bytes, GDRAM2NRAM, stride, bytes, batch - 1);
  __memcpy(p, y + taskId * count, bytes, GDRAM2NRAM, stride, bytes, batch - 1);
  for (int tile = taskId; tile < tiles; tile += taskDim) {
    if (tile + taskDim < tiles) {
      const int offset = (tile + taskDim) * count;
      __memcpy_async(next, dy + offset, bytes, GDRAM2NRAM, stride, bytes, batch - 1);
      __memcpy_async(other, y + offset, bytes, GDRAM2NRAM, stride, bytes, batch - 1);
    }
    if (tile != taskId)
      __memcpy_async(dx + (tile - taskDim) * count, prev, bytes, NRAM2GDRAM,
                     bytes, stride, batch - 1);

    // On MLU590 the pool accumulates even and odd columns separately.
    // Column 1024 belongs to the even chain before the final addition.
    // Never pool the padding, which can contain NaNs from an earlier tile.
    __bang_mul(product, g, p, n);
    __bang_transpose(g, product, batch, pitch);
    __bang_sumpool(dot, g, batch, width, 1, width, 1);
    // Preserve the separately rounded products used by CNNL ACCURATE.
#pragma unroll
    for (int row = 0; row < batch; ++row)
      __bang_mul_scalar(g + row * pitch, p + row * pitch, dot[row], pitch);
    __bang_sub(g, product, g, n);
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
  __memcpy(dx + last * count, prev, bytes, NRAM2GDRAM, bytes, stride, batch - 1);
}
} // namespace

void launch_bang_softmax_backward_vision(const void *dy, const void *y, void *dx, int tiles,
                                         cnrtQueue_t queue) {
  const cnrtDim3_t grid = {32, 1, 1};
  vision<<<grid, cnrtFuncTypeBlock, queue>>>(static_cast<const float *>(dy),
      static_cast<const float *>(y), static_cast<float *>(dx), tiles);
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
        !a.output.numel() || a.output.numel() > INT32_MAX / sizeof(float) ||
        a.output.numel() % (width * batch))
      return Support::No("Vision SoftmaxBackward requires full contiguous FP32 1025x1025 tiles");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    launch_bang_softmax_backward_vision(a.grad_output.data(), a.output.data(), output_of(a.grad_input),
        a.output.numel() / (width * batch), static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(VARIANT, Vision)
