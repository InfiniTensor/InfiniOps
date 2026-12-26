#include "../../numeric.h"

struct BangMulScalar {
  BangArray input, out;
  int count;
  float alpha;
};
void launch_bang_mul_scalar_strided(BangMulScalar, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangMulScalar a) {
  for (int i = taskId; i < a.count; i += taskDim)
    store(a.out, i, load(a.input, i) * a.alpha);
}

// The contract excludes overlapping output elements. Matching strides and
// exactly count storage slots therefore imply the same dense permutation.
bool same_dense_order(const BangMulScalar &a) {
  int span = 1;
  for (int d = 0; d < a.out.rank; ++d) {
    if (a.input.stride[d] != a.out.stride[d]) return false;
    span += (a.out.shape[d] - 1) * a.out.stride[d];
  }
  return span == a.count;
}

// Input/output may use different row pitches, e.g. converting between
// head-major and sequence-major. Bound both DMA pitches in bytes.
bool can_tile_rows(const BangMulScalar &a) {
  const int d = a.out.rank - 1;
  if (d < 1 || a.input.stride[d] != 1 || a.out.stride[d] != 1) return false;
  const int width = a.out.shape[d];
  const int src = a.input.stride[d - 1], dst = a.out.stride[d - 1];
  return width <= 4096 && width % 64 == 0 && src >= width && dst >= width &&
         src <= INT32_MAX / 4 && dst <= INT32_MAX / 4;
}

template<class T, int tile>
__mlu_func__ void scale(T *data, float alpha, int n) {
  if constexpr (sizeof(T) == 2) {
    __nram__ float work[tile];
    __bang_bfloat162float(work, data, n);
    __bang_mul_scalar(work, work, alpha, n);
    __bang_float2bfloat16_rn(data, work, n);
    // Canonicalize NaNs as in pack_bf16, reusing the dead FP32 tile.
    using Word = unsigned short;
    auto *raw = reinterpret_cast<Word *>(data);
    auto *mask = reinterpret_cast<Word *>(work);
    auto *delta = mask + tile;
    __bang_band_scalar(mask, raw, Word(0x7fff), n);
    __bang_gt_scalar(mask, mask, Word(0x7f80), n);
    __bang_bxor_scalar(delta, raw, Word(0x7fc0), n);
    __bang_mul(delta, delta, mask, n);
    __bang_bxor(raw, raw, delta, n);
  } else {
    __bang_mul_scalar(data, data, alpha, n);
  }
}

template<class T>
__mlu_global__ void dense(const T *x, T *y, int count, float alpha) {
  if (__is_mpu()) return;
  constexpr int capacity = 24576;
  __nram__ T data[capacity];
  // Balance short views across the grid in whole 256-element units.
  const int share = (count + taskDim * 256 - 1) / (taskDim * 256) * 256;
  const int tile = share < capacity ? share : capacity;
  for (int i = taskId * tile; i < count; i += taskDim * tile) {
    const int n = count - i < tile ? count - i : tile;
    const int padded = (n + 63) / 64 * 64;
    if (n != padded)
      __bang_write_value(reinterpret_cast<unsigned *>(data + padded - 64),
                         64 * sizeof(T) / sizeof(unsigned), 0U);
    __memcpy(data, x + i, n * sizeof(T), GDRAM2NRAM);
    scale<T, capacity>(data, alpha, padded);
    __memcpy(y + i, data, n * sizeof(T), NRAM2GDRAM);
  }
}

template<class T>
__mlu_global__ void pitched(BangMulScalar a) {
  if (__is_mpu()) return;
  constexpr int capacity = 8192;
  __nram__ T data[capacity];
  const int d = a.out.rank - 2;
  const int height = a.out.shape[d], width = a.out.shape[d + 1];
  const int batch = capacity / width, bytes = width * sizeof(T);
  // Each group stays within a single matrix. Every tile reads all of
  // its elements before writing, including when x and y alias exactly.
  const int groups = (height + batch - 1) / batch;
  const int tiles = a.count / (height * width) * groups;
  for (int i = taskId; i < tiles; i += taskDim) {
    const int row = i % groups * batch;
    const int n = height - row < batch ? height - row : batch;
    const int start = (i / groups * height + row) * width;
    const auto *x = static_cast<const T *>(a.input.data) + physical(a.input, start);
    auto *y = static_cast<T *>(a.out.data) + physical(a.out, start);
    __memcpy(data, x, bytes, GDRAM2NRAM, bytes, a.input.stride[d] * sizeof(T), n - 1);
    scale<T, capacity>(data, a.alpha, n * width);
    __memcpy(y, data, bytes, NRAM2GDRAM, a.out.stride[d] * sizeof(T), bytes, n - 1);
  }
}

template<class T>
void launch(const BangMulScalar &a, cnrtDim3_t grid, cnrtQueue_t queue) {
  if (same_dense_order(a))
    dense<<<grid, cnrtFuncTypeUnion1, queue>>>(static_cast<const T *>(a.input.data),
        static_cast<T *>(a.out.data), a.count, a.alpha);
  else if (can_tile_rows(a))
    pitched<T><<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  else
    compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
}
} // namespace

void launch_bang_mul_scalar_strided(BangMulScalar a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  if (a.count >= 32 && a.input.type == kBangF32)
    launch<float>(a, grid, queue);
  else if (a.count >= 32 && a.input.type == kBangBF16)
    launch<bfloat16_t>(a, grid, queue);
  else
    compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/mul_scalar.h>
namespace {
struct Native final : Numeric<contracts::MulScalar> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    launch_bang_mul_scalar_strided({array_of(a.input), array_of(a.out), int(a.out.numel()),
        float(v.alpha)},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
