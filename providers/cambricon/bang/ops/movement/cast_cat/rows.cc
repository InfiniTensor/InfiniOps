#include "../../device.h"

#include <cstdint>

namespace cambricon_cast_cat {
struct Slice {
  const unsigned short *src;
  std::size_t width;
};

// The launch copies its arguments. No device pointer table or plan-owned
// address can be shared by concurrent executions on different streams.
struct Batch {
  static constexpr int capacity = 60;
  Slice slices[capacity];
  std::size_t rows, pitch;
  int count;
};
static_assert(sizeof(Batch) + sizeof(float *) <= 1024);
} // namespace cambricon_cast_cat
using cambricon_cast_cat::Batch;

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void cast_cat_rows(float *out, Batch batch) {
  if (__is_mpu()) return;
  constexpr int tile = 32768;
  __nram__ bfloat16_t bf[2][tile];
  __nram__ float fp[2][tile];
  int bank = 0, valid = 0;
  float *dest = nullptr;
  std::size_t next = taskId;
  for (int i = 0; i < batch.count; ++i) {
    const auto &slice = batch.slices[i];
    const auto width = slice.width;
    const auto count = batch.rows * ((width - 1) / tile + 1);
    // Keep the round-robin task assignment and pending DMA across inputs.
    for (; next < count; next += taskDim) {
      const auto row = next % batch.rows;
      const auto col = next / batch.rows * tile;
      const int n = width - col < tile ? width - col : tile;
      if (n % 64) {
        auto *tail = reinterpret_cast<unsigned short *>(bf[bank]) + n / 64 * 64;
        __bang_write_value(tail, 64, static_cast<unsigned short>(0));
        __sync();
      }
      __memcpy_async(bf[bank], slice.src + row * width + col, n * 2, GDRAM2NRAM);
      if (valid) __memcpy_async(dest, fp[1 - bank], valid * 4, NRAM2GDRAM);
      __sync();
      // This conversion has the same NaN encoding as dense CNNL widening.
      __bang_bfloat162float(fp[bank], bf[bank], (n + 63) / 64 * 64);
      __sync();
      dest = out + row * batch.pitch + col;
      valid = n;
      bank ^= 1;
    }
    next -= count;
    out += width;
  }
  if (valid) __memcpy(dest, fp[1 - bank], valid * 4, NRAM2GDRAM);
}
} // namespace

void launch_bang_cast_cat_rows(cnrtQueue_t queue, float *out, const Batch &batch) {
  const cnrtDim3_t grid = {4, 8, 1};
  cast_cat_rows<<<grid, cnrtFuncTypeUnion1, queue>>>(out, batch);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/cast_cat.h>
void launch_bang_cast_cat_rows(cnrtQueue_t, float *, const Batch &);

namespace {
struct Rows final : sdk::Implementation<contracts::CastCat> {
  static Support supports(const Context &ctx, const Args &args, const Attrs &attrs) {
    int isa = 0;
    unsigned long long id = 0;
    if (ctx.device.type() != Device::Type::kCambricon || !active_queue(ctx) ||
        cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, ctx.device.index()) != cnrtSuccess ||
        isa != 592 || cnrtQueueGetId(static_cast<cnrtQueue_t>(ctx.stream), &id) != cnrtSuccess)
      return Support::No("CastCat rows requires an active MTP592 queue");
    if (args.out.ndim() != 2 || (attrs.dim != 1 && attrs.dim != -1) || !args.out.IsContiguous())
      return Support::No("CastCat rows requires a dense matrix output and the last axis");
    for (const auto &input : args.inputs)
      if (input.numel() && !input.IsContiguous())
        return Support::No("CastCat rows requires dense inputs");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &args, const Attrs &) override {
    if (!args.out.numel()) return;
    auto *dst = static_cast<float *>(output_of(args.out));
    Batch batch{};
    batch.rows = args.out.size(0);
    batch.pitch = args.out.size(1);
    std::size_t columns = 0;
    auto flush = [&] {
      launch_bang_cast_cat_rows(static_cast<cnrtQueue_t>(ctx.stream), dst, batch);
      dst += columns;
      columns = 0;
      batch.count = 0;
    };
    for (const auto &input : args.inputs) {
      if (!input.size(1)) continue;
      batch.slices[batch.count++] = {static_cast<const unsigned short *>(input.data()), input.size(1)};
      columns += input.size(1);
      if (batch.count == Batch::capacity) flush();
    }
    if (batch.count) flush();
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Rows)
