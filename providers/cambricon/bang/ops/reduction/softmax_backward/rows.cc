#include "../../device.h"

constexpr int row_capacity = 8192;
void launch_bang_softmax_backward_rows(const void *, const void *, void *, int, int,
                                       bool, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
static_assert(sizeof(bfloat16_t) == 2 && sizeof(float) == 4 && sizeof(unsigned) == 4);

// Keep both operands in NRAM until after the FP32 dot product. Only the
// final gradient is rounded to the storage type.
template<class T, int capacity, int rows>
__mlu_func__ void backward(T *dy, T *y, int pitch) {
  __nram__ float grad[sizeof(T) == 2 ? capacity : 64];
  __nram__ float prob[sizeof(T) == 2 ? capacity : 64];
  __nram__ float product[capacity];
  float *g, *p;
  const int n = pitch * rows;
  if constexpr (sizeof(T) == 2) {
    g = grad;
    p = prob;
    __bang_bfloat162float(g, dy, n);
    __bang_bfloat162float(p, y, n);
  } else {
    g = dy;
    p = y;
  }
  __bang_mul(product, g, p, n);
  float dot[rows];
#pragma unroll
  for (int r = 0; r < rows; ++r)
    dot[r] = __bang_sum(product + r * pitch, pitch);
#pragma unroll
  for (int r = 0; r < rows; ++r)
    __bang_add_scalar(g + r * pitch, g + r * pitch, -dot[r], pitch);
  __bang_mul(g, g, p, n);
  if constexpr (sizeof(T) == 2) __bang_float2bfloat16_rn(dy, g, n);
}

template<class T>
__mlu_global__ void single(const T *dy, const T *y, T *dx, int rows, int width) {
  if (__is_mpu()) return;
  __nram__ T g[row_capacity], p[row_capacity];
  const int padded = (width + 63) / 64 * 64;
  const int bytes = width * sizeof(T);
  for (int r = taskId; r < rows; r += taskDim) {
    // Clear both tails on every use, including after a non-finite row.
    if (padded != width) {
      const int words = 64 * sizeof(T) / sizeof(unsigned);
      __bang_write_value(reinterpret_cast<unsigned *>(g + padded - 64), words, 0U);
      __bang_write_value(reinterpret_cast<unsigned *>(p + padded - 64), words, 0U);
    }
    __memcpy(g, dy + r * width, bytes, GDRAM2NRAM);
    __memcpy(p, y + r * width, bytes, GDRAM2NRAM);
    backward<T, row_capacity, 1>(g, p, padded);
    __memcpy(dx + r * width, g, bytes, NRAM2GDRAM);
  }
}

// The gradient tile is also the output. Rotate three gradient slots and
// two probability slots to overlap the previous store and next two reads.
template<class T, int width, int batch>
__mlu_global__ void tiled(const T *dy, const T *y, T *dx, int tiles) {
  constexpr int pitch = (width + 63) / 64 * 64;
  constexpr int n = pitch * batch, count = width * batch;
  constexpr int words = n * sizeof(T) / sizeof(unsigned);
  constexpr int stride = pitch * sizeof(T), bytes = width * sizeof(T);
  if (__is_mpu() || taskId >= tiles) return;
  __nram__ T grads[3][n], probs[2][n];
  T *prev = grads[2], *g = grads[0], *next = grads[1];
  T *p = probs[0], *other = probs[1];
  if constexpr (width != pitch) {
    __bang_write_value(reinterpret_cast<unsigned *>(g), words, 0U);
    __bang_write_value(reinterpret_cast<unsigned *>(p), words, 0U);
    __bang_write_value(reinterpret_cast<unsigned *>(other), words, 0U);
  }
  __memcpy(g, dy + taskId * count, bytes, GDRAM2NRAM, stride, bytes, batch - 1);
  __memcpy(p, y + taskId * count, bytes, GDRAM2NRAM, stride, bytes, batch - 1);
  for (int i = taskId; i < tiles; i += taskDim) {
    if (i + taskDim < tiles) {
      // Probability slots are read-only. A gradient slot can contain NaNs
      // from an earlier result, so clear it before refilling partial rows.
      if constexpr (width != pitch)
        __bang_write_value(reinterpret_cast<unsigned *>(next), words, 0U);
      const int offset = (i + taskDim) * count;
      __memcpy_async(next, dy + offset, bytes, GDRAM2NRAM, stride, bytes, batch - 1);
      __memcpy_async(other, y + offset, bytes, GDRAM2NRAM, stride, bytes, batch - 1);
    }
    if (i != taskId)
      __memcpy_async(dx + (i - taskDim) * count, prev, bytes, NRAM2GDRAM, bytes, stride, batch - 1);
    backward<T, n, batch>(g, p, pitch);
    __sync();
    T *free = prev;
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

template<class T>
void launch(const void *dy, const void *y, void *dx, int rows, int width, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {32, 1, 1};
  if (width == 4096 && rows % 4 == 0)
    tiled<T, 4096, 4><<<grid, cnrtFuncTypeBlock, queue>>>(static_cast<const T *>(dy),
        static_cast<const T *>(y), static_cast<T *>(dx), rows / 4);
  else if (width == 1025 && rows % 16 == 0)
    tiled<T, 1025, 16><<<grid, cnrtFuncTypeBlock, queue>>>(static_cast<const T *>(dy),
        static_cast<const T *>(y), static_cast<T *>(dx), rows / 16);
  else
    single<<<grid, cnrtFuncTypeBlock, queue>>>(static_cast<const T *>(dy), static_cast<const T *>(y),
        static_cast<T *>(dx), rows, width);
}
} // namespace

void launch_bang_softmax_backward_rows(const void *dy, const void *y, void *dx, int rows,
                                       int width, bool bf16, cnrtQueue_t queue) {
  if (bf16) launch<bfloat16_t>(dy, y, dx, rows, width, queue);
  else launch<float>(dy, y, dx, rows, width, queue);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/softmax_backward.h>
namespace {
struct Rows final : sdk::Implementation<contracts::SoftmaxBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    const auto type = a.output.dtype();
    if (ctx.device.type() != Device::Type::kCambricon || !active_queue(ctx) ||
        a.output.device() != ctx.device || a.grad_output.device() != ctx.device ||
        a.grad_input.device() != ctx.device)
      return Support::No("SoftmaxBackward rows requires the current MLU device and queue");
    if ((type != DataType::kBFloat16 && type != DataType::kFloat32) ||
        a.grad_input.dtype() != type || a.grad_output.dtype() != type)
      return Support::No("SoftmaxBackward rows requires matching BF16 or FP32");
    if (!a.output.ndim() || (v.dim != -1 && v.dim != int64_t(a.output.ndim()) - 1) ||
        !a.output.IsContiguous() || !a.grad_input.IsContiguous() ||
        !a.grad_output.IsContiguous() || a.output.size(-1) > row_capacity ||
        a.output.numel() > INT32_MAX / a.output.element_size())
      return Support::No("SoftmaxBackward rows requires bounded contiguous last-axis rows");
    return Support::Yes();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.output.numel()) return;
    const int width = a.output.size(-1);
    launch_bang_softmax_backward_rows(a.grad_output.data(), a.output.data(), output_of(a.grad_input),
        a.output.numel() / width, width, a.output.dtype() == DataType::kBFloat16,
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
// The parallel dot product changes FP32 addition order. Do not intercept
// the ordered strided fallback when the primary rejects a BF16 binding.
INFINIOPS_IMPLEMENTATION(VARIANT, Rows)
