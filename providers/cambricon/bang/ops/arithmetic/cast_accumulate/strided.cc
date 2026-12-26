#include "../../numeric.h"

struct BangCastAccumulate {
  BangArray input, out;
  int count;
};
void launch_bang_cast_accumulate_strided(BangCastAccumulate, cnrtQueue_t);
void launch_bang_cast_accumulate_dense(const void *, void *, int, bool, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void compute(BangCastAccumulate a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const float x = load(a.input, i);
    store(a.out, i, load(a.out, i) + x);
  }
}

// Each task owns disjoint tiles. Only the last vector needs padding in NRAM.
__mlu_global__ void accumulate_dense(const unsigned short *input, float *out, int count, bool bf16) {
  if (__is_mpu()) return;
  constexpr int capacity = 16384;
  __nram__ unsigned short packed[capacity];
  __nram__ float converted[capacity], master[capacity];
  const int wave = taskDim * 64;
  const int tile = count < capacity * taskDim ? (count + wave - 1) / wave * 64 : capacity;
  for (int start = taskId * tile; start < count; start += taskDim * tile) {
    const int n = count - start < tile ? count - start : tile;
    const int padded = (n + 63) / 64 * 64;
    if (padded != n) {
      __bang_write_value(packed + (padded - 64), 64, std::uint16_t{0});
      __bang_write_value(master + (padded - 64), 64, 0.0f);
    }
    __memcpy(packed, input + start, n * sizeof(unsigned short), GDRAM2NRAM);
    __memcpy_async(master, out + start, n * sizeof(float), GDRAM2NRAM);
    if (bf16)
      __bang_bfloat162float(converted, reinterpret_cast<bfloat16_t *>(packed), padded);
    else
      __bang_half2float(converted, reinterpret_cast<half *>(packed), padded);
    __sync_io();
    __bang_add(master, master, converted, padded);
    __memcpy(out + start, master, n * sizeof(float), NRAM2GDRAM);
  }
}
} // namespace
void launch_bang_cast_accumulate_dense(const void *input, void *out, int count, bool bf16, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  accumulate_dense<<<grid, cnrtFuncTypeUnion1, queue>>>(
      static_cast<const unsigned short *>(input), static_cast<float *>(out), count, bf16);
  check_bang_launch();
}
void launch_bang_cast_accumulate_strided(BangCastAccumulate a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/cast_accumulate.h>
namespace {
struct Native final : Numeric<contracts::CastAccumulate> {
  static bool dense(const Args &a) {
    return a.input.IsContiguous() && a.out.IsContiguous();
  }
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    // Extend only contiguous BF16. Flat FP32 byte offsets must fit int32.
    if (a.input.dtype() == DataType::kBFloat16 && a.out.numel() > (1u << 22) &&
        a.out.numel() <= INT32_MAX / sizeof(float) &&
        a.out.ndim() <= 5 && a.input.device() == ctx.device && a.out.device() == ctx.device &&
        active_queue(ctx) && dense(a))
      return Support::Yes();
    return domain(ctx, a);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    if (dense(a))
      return launch_bang_cast_accumulate_dense(a.input.data(), output_of(a.out), int(a.out.numel()),
                                               a.input.dtype() == DataType::kBFloat16, queue);
    launch_bang_cast_accumulate_strided({array_of(a.input), array_of(a.out), int(a.out.numel())}, queue);
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
