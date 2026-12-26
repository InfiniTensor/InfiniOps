#include "../../device.h"

constexpr int row_capacity = 8192;
void launch_bang_softmax_long_rows(const void *, void *, int, int, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
// Each task rotates three NRAM tiles. Read the next tile and write the
// previous one while computing this tile. The fence protects both transfers.
template <int tile_width, int tile_rows>
__mlu_global__ void pipelined(const float *input, float *out, int rows) {
  constexpr int elements = tile_width * tile_rows;
  constexpr int bytes = elements * sizeof(float);
  constexpr int lanes = 128;
  constexpr int groups = tile_width / lanes;
  const int tiles = (rows + tile_rows - 1) / tile_rows;
  const int valid = (rows - (tiles - 1) * tile_rows) * tile_width;
  const int tail = valid * sizeof(float);
  if (__is_mpu() || taskId >= tiles) return;
  __nram__ float slots[3][elements];
  float *prev = slots[2], *cur = slots[0], *next = slots[1];
  // Only the task owning the final tile can have missing rows. Initialize
  // those rows separately so that DMA never shares a destination with fill.
  if (taskId == tiles - 1 && tail < bytes)
    __bang_write_value(cur + valid, elements - valid, 0.f);
  __memcpy(cur, input + taskId * elements, taskId == tiles - 1 ? tail : bytes, GDRAM2NRAM);
  for (int tile = taskId; tile < tiles; tile += taskDim) {
    if (tile + taskDim < tiles) {
      if (tile + taskDim == tiles - 1 && tail < bytes)
        __bang_write_value(next + valid, elements - valid, 0.f);
      __memcpy_async(next, input + (tile + taskDim) * elements,
                     tile + taskDim == tiles - 1 ? tail : bytes, GDRAM2NRAM);
    }
    if (tile != taskId)
      __memcpy_async(out + (tile - taskDim) * elements, prev, bytes, NRAM2GDRAM);

    __nram__ float maxima[tile_rows][64];
#pragma unroll
    for (int j = 0; j < tile_rows; ++j)
      __bang_nan_argmax(maxima[j], cur + j * tile_width, tile_width);

    // A NaN or an infinite maximum poisons the sum, including all -inf.
#pragma unroll
    for (int j = 0; j < tile_rows; ++j) {
      float *row = cur + j * tile_width;
      __bang_add_scalar(row, row, -maxima[j][0], tile_width);
    }
    __bang_exp(cur, cur, elements);

    // Preserve the original reduction tree of each width. The short rows
    // used a single full-width sum before pipelining.
    float sums[tile_rows];
    if constexpr (tile_width == 4096) {
      __nram__ float scratch[lanes * tile_rows];
      __bang_sumpool(scratch, cur, lanes, tile_rows, groups, 1, groups, groups, 1);
#pragma unroll
      for (int j = 0; j < tile_rows; ++j)
        sums[j] = __bang_sum(scratch + j * lanes, lanes);
    } else {
#pragma unroll
      for (int j = 0; j < tile_rows; ++j)
        sums[j] = __bang_sum(cur + j * tile_width, tile_width);
    }
#pragma unroll
    for (int j = 0; j < tile_rows; ++j) {
      float *row = cur + j * tile_width;
      __bang_mul_scalar(row, row, 1.f / sums[j], tile_width);
    }
    __sync();
    float *free_slot = prev;
    prev = cur;
    cur = next;
    next = free_slot;
  }
  const int last = taskId + ((tiles - 1 - taskId) / taskDim) * taskDim;
  __memcpy(out + last * elements, prev, last == tiles - 1 ? tail : bytes, NRAM2GDRAM);
}

// Other row widths retain a bounded one-row implementation. Padding
// participates only in the reduction, never in the output transfer.
__mlu_global__ void rows_kernel(const float *input, float *out, int rows, int width) {
  if (__is_mpu()) return;
  __nram__ float x[row_capacity], peak[64];
  const int padded = (width + 63) / 64 * 64;
  const int bytes = width * sizeof(float);
  for (int row = taskId; row < rows; row += taskDim) {
    const int offset = row * width;
    if (width != padded) __bang_write_value(x, padded, -INFINITY);
    __memcpy(x, input + offset, bytes, GDRAM2NRAM);
    __bang_nan_argmax(peak, x, padded);
    __bang_add_scalar(x, x, -peak[0], padded);
    __bang_exp(x, x, padded);
    const float sum = __bang_sum(x, padded);
    __bang_mul_scalar(x, x, 1.f / sum, padded);
    __memcpy(out + offset, x, bytes, NRAM2GDRAM);
  }
}
} // namespace

void launch_bang_softmax_long_rows(const void *input, void *out, int rows, int width,
                                   cnrtQueue_t queue) {
  const cnrtDim3_t grid = {32, 1, 1};
  auto *x = static_cast<const float *>(input);
  auto *y = static_cast<float *>(out);
  if (width == 4096)
    pipelined<4096, 10><<<grid, cnrtFuncTypeBlock, queue>>>(x, y, rows);
  else if (width == 2048 && rows >= 1024)
    pipelined<2048, 16><<<grid, cnrtFuncTypeBlock, queue>>>(x, y, rows);
  else if (width == 1024 && rows >= 1024)
    pipelined<1024, 16><<<grid, cnrtFuncTypeBlock, queue>>>(x, y, rows);
  else
    rows_kernel<<<grid, cnrtFuncTypeBlock, queue>>>(x, y, rows, width);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/softmax.h>
namespace {
struct LongRows final : sdk::Implementation<contracts::Softmax> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    const auto dtype = a.input.dtype();
    if (ctx.device.type() != Device::Type::kCambricon || !active_queue(ctx) ||
        a.input.device() != ctx.device || a.out.device() != ctx.device)
      return Support::No("Softmax rows requires the current MLU device and queue");
    if (dtype != a.out.dtype() || dtype != DataType::kFloat32)
      return Support::No("Softmax rows requires matching FP32");
    std::size_t axis = 0;
    if (!rules::reduction_detail::axis_index(a.input, v.dim, axis) ||
        axis + 1 != a.input.ndim() || !a.input.IsContiguous() || !a.out.IsContiguous() ||
        a.input.size(axis) > row_capacity || a.input.numel() > INT32_MAX / a.input.element_size())
      return Support::No("Softmax rows requires contiguous bounded last-axis rows");
    return Support::Yes();
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    const int width = a.input.size(-1);
    launch_bang_softmax_long_rows(a.input.data(), output_of(a.out), a.input.numel() / width,
                                    width, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(VARIANT, LongRows)
