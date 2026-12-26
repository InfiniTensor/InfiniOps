#include "../../numeric.h"

struct BangCast {
  BangArray input, out;
  int count;
};
void launch_bang_cast_strided(BangCast, cnrtQueue_t);

struct BangCastRows {
  const unsigned short *src;
  float *dst;
  std::size_t rows, width, pitch;
};
void launch_bang_cast_rows(BangCastRows, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
#include "row_tail.h"
namespace {
__mlu_global__ void compute(BangCast a) {
  for (int i = taskId; i < a.count; i += taskDim)
    store(a.out, i, load(a.input, i));
}

// A tile never crosses a destination row. Keep both byte offsets and tile
// arithmetic wide even when the last FP32 row starts beyond 2 GiB.
__mlu_global__ void cast_rows(BangCastRows a) {
  if (__is_mpu()) return;
  constexpr std::size_t tile = 4096;
  __nram__ unsigned short packed[tile];
  __nram__ float values[tile];
  const auto per_row = (a.width - 1) / tile + 1;
  for (std::size_t block = taskId; block < a.rows * per_row; block += taskDim) {
    const auto row = block / per_row;
    const auto col = block % per_row * tile;
    const auto n = a.width - col < tile ? a.width - col : tile;
    const auto padded = prepare_cast_tail(packed, static_cast<unsigned>(n));
    __memcpy(packed, a.src + row * a.width + col, n * sizeof(unsigned short), GDRAM2NRAM);
    __bang_bfloat162float(values, reinterpret_cast<bfloat16_t *>(packed), padded);
    __memcpy(a.dst + row * a.pitch + col, values, n * sizeof(float), NRAM2GDRAM);
  }
}

// Whole tiles can be prefetched from the linear input. Each core alternates
// two slots (384 KiB total), overlapping conversion with the previous store
// and next load. The sync completes both before their slots are reused.
constexpr std::size_t full_tile = 32768;
__mlu_global__ void cast_full_rows(BangCastRows a) {
  if (__is_mpu()) return;
  __nram__ unsigned short packed[2 * full_tile];
  __nram__ float values[2 * full_tile];
  const auto count = a.rows * a.width;
  const auto step = taskDim * full_tile;
  std::size_t slot = 0, offset = taskId * full_tile;
  if (offset >= count) return;
  __memcpy(packed, a.src + offset, full_tile * sizeof(unsigned short), GDRAM2NRAM);
  for (; offset < count; offset += step) {
    if (offset + step < count)
      __memcpy_async(packed + (full_tile - slot), a.src + offset + step,
                     full_tile * sizeof(unsigned short), GDRAM2NRAM);
    __bang_bfloat162float(values + slot, reinterpret_cast<bfloat16_t *>(packed + slot), full_tile);
    __sync();
    const auto row = offset / a.width;
    const auto col = offset - row * a.width;
    __memcpy_async(a.dst + row * a.pitch + col, values + slot,
                   full_tile * sizeof(float), NRAM2GDRAM);
    slot = full_tile - slot;
  }
  __sync();
}
} // namespace
void launch_bang_cast_strided(BangCast a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
void launch_bang_cast_rows(BangCastRows a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  if (a.width % full_tile == 0 && a.rows * a.width >= grid.x * grid.y * full_tile)
    cast_full_rows<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  else
    cast_rows<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/cast.h>
namespace {
struct Native final : Numeric<contracts::Cast> {
  // Keep the existing span bound, but lift the scalar kernel's count
  // limit only for contiguous BF16 matrices widened into pitched FP32.
  static bool row_layout(const Args &a) {
    const auto &x = a.input;
    const auto &y = a.out;
    if (x.dtype() != DataType::kBFloat16 || y.dtype() != DataType::kFloat32 ||
        x.ndim() != 2 || x.shape() != y.shape() || !x.IsContiguous() ||
        y.size(0) < 2 || !y.size(1) || y.stride(1) != 1 || y.stride(0) <= 0)
      return false;
    constexpr std::size_t limit = INT32_MAX / 2;
    const auto pitch = static_cast<std::size_t>(y.stride(0));
    const auto width = y.size(1);
    return pitch > width && width <= limit &&
           y.size(0) - 1 <= (limit - (width - 1)) / pitch;
  }
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (a.input.dtype() == a.out.dtype()) return Support::No("mixed floating cast only");
    if (row_layout(a) && ctx.device.type() == Device::Type::kCambricon &&
        a.input.device() == ctx.device && a.out.device() == ctx.device && active_queue(ctx))
      return Support::Yes();
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    if (row_layout(a))
      return launch_bang_cast_rows({static_cast<const unsigned short *>(a.input.data()),
          static_cast<float *>(output_of(a.out)), a.out.size(0), a.out.size(1),
          static_cast<std::size_t>(a.out.stride(0))}, static_cast<cnrtQueue_t>(ctx.stream));
    launch_bang_cast_strided({array_of(a.input), array_of(a.out), int(a.out.numel())},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
