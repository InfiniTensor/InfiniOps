#include "../../device.h"

namespace {
constexpr int clusters = 8, cores = 4, workers = clusters * cores;
constexpr int lanes = 64, capacity = 32768;
constexpr int wave = workers * lanes;
} // namespace

void launch_bang_cast_stripes(const void *, void *, int, bool, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
// Only the final partial vector needs padding. Clear it locally before
// loading its valid prefix, so neither DMA touches storage past the tensor.
template <bool Wide>
__mlu_func__ void pad_tail(bfloat16_t *bf, float *fp, int length) {
  if (length % lanes == 0) return;
  const int start = length / lanes * lanes;
  if constexpr (Wide)
    __bang_write_value(reinterpret_cast<unsigned short *>(bf) + start, lanes, (unsigned short)0);
  else
    __bang_write_value(fp + start, lanes, 0.f);
  __sync();
}

// Keep both input and output buffers disjoint. A store from the preceding
// tile and the following load use opposite types in the same inactive bank.
template <bool Wide, bool Two>
__mlu_global__ void stripes(const void *x, void *y, int n, int tile) {
  if (__is_mpu()) return;
  __nram__ bfloat16_t bf[2][capacity];
  __nram__ float fp[2][capacity];
  const int step = taskDim * tile;
  const int start = taskId * tile;
  if (!Two && start >= n) return;
  const int first = Two || n - start >= tile ? tile : n - start;
  auto in = static_cast<const char *>(x);
  auto out = static_cast<char *>(y);
  if constexpr (!Two) pad_tail<Wide>(bf[0], fp[0], first);
  if constexpr (Wide)
    __memcpy(bf[0], in + start * 2, first * 2, GDRAM2NRAM);
  else
    __memcpy(fp[0], in + start * 4, first * 4, GDRAM2NRAM);

  const int count = Two ? 2 : (n - start + step - 1) / step;
  for (int part = 0; part < count; ++part) {
    const int i = start + part * step;
    const int s = part & 1;
    if (part + 1 < count) {
      const int next = Two || n - i - step >= tile ? tile : n - i - step;
      if constexpr (!Two) pad_tail<Wide>(bf[1 - s], fp[1 - s], next);
      if constexpr (Wide)
        __memcpy_async(bf[1 - s], in + (i + step) * 2, next * 2, GDRAM2NRAM);
      else
        __memcpy_async(fp[1 - s], in + (i + step) * 4, next * 4, GDRAM2NRAM);
    }
    if (part) {
      if constexpr (Wide)
        __memcpy_async(out + (i - step) * 4, fp[1 - s], tile * 4, NRAM2GDRAM);
      else
        __memcpy_async(out + (i - step) * 2, bf[1 - s], tile * 2, NRAM2GDRAM);
    }
    const int length = Two || n - i >= tile ? tile : n - i;
    const int padded = Two ? length : (length + lanes - 1) / lanes * lanes;
    if constexpr (Wide)
      __bang_bfloat162float(fp[s], bf[s], padded);
    else
      __bang_float2bfloat16_rn(bf[s], fp[s], padded);
    __sync();
    if (part + 1 == count) {
      if constexpr (Wide)
        __memcpy(out + i * 4, fp[s], length * 4, NRAM2GDRAM);
      else
        __memcpy(out + i * 2, bf[s], length * 2, NRAM2GDRAM);
    }
  }
}

template <bool Wide>
void submit(const void *x, void *y, int n, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {cores, clusters, 1};
  if (n % (2 * wave) == 0 && n <= 2 * workers * capacity) {
    stripes<Wide, true><<<grid, cnrtFuncTypeUnion1, queue>>>(x, y, n, n / (2 * workers));
  } else {
    const int parts = (n + workers * capacity - 1) / (workers * capacity);
    const int tile = (n + parts * wave - 1) / (parts * wave) * lanes;
    stripes<Wide, false><<<grid, cnrtFuncTypeUnion1, queue>>>(x, y, n, tile);
  }
}
} // namespace

void launch_bang_cast_stripes(const void *x, void *y, int n, bool wide, cnrtQueue_t queue) {
  if (wide) submit<true>(x, y, n, queue);
  else submit<false>(x, y, n, queue);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/cast.h>
#include <infini/ops/online.h>

namespace {
struct DenseStripes final : sdk::Implementation<contracts::Cast> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    const auto from = a.input.dtype(), to = a.out.dtype();
    constexpr auto bf = DataType::kBFloat16, fp = DataType::kFloat32;
    const auto n = a.out.numel();
    // Up to four balanced waves. Cast validation enforces equal counts
    // and disjoint storage for mixed types, including on rebind.
    if (!((from == bf && to == fp) || (from == fp && to == bf)) ||
        !a.input.IsContiguous() || !a.out.IsContiguous() || n < wave ||
        n > 4 * workers * capacity ||
        reinterpret_cast<std::uintptr_t>(a.input.data()) % a.input.element_size() ||
        reinterpret_cast<std::uintptr_t>(a.out.data()) % a.out.element_size())
      return Support::No("requires dense, naturally aligned BF16/FP32 vectors");

    int isa = 0;
    unsigned long long id = 0;
    if (ctx.device.type() != Device::Type::kCambricon || !active_queue(ctx) ||
        cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, ctx.device.index()) != cnrtSuccess ||
        isa != 592 || cnrtQueueGetId(static_cast<cnrtQueue_t>(ctx.stream), &id) != cnrtSuccess)
      return Support::No("requires an active MTP592 device and explicit queue");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    launch_bang_cast_stripes(a.input.data(), output_of(a.out), int(a.out.numel()),
                             a.input.dtype() == DataType::kBFloat16,
                             static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(CANDIDATE, DenseStripes)
