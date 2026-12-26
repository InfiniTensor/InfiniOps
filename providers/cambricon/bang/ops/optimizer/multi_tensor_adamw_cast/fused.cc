#include "../../device.h"

struct AdamwBatch {
  static constexpr int capacity = 32;
  struct Shard {
    const void *grad;
    float *master, *m, *v;
    std::int64_t *step;
    void *param;
    int n;
  } shards[capacity];
  int count;
  float lr, decay, beta1, beta2, eps;
  float a, b, second1, second2, log1, log2;
};
static_assert(sizeof(AdamwBatch) < 2048);
void launch_bang_adamw_cast(AdamwBatch, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
using BF = __bang_bfloat16;
constexpr int tile = 4096;

// MLU scalar address arithmetic truncates a native 64-bit increment.
// Operate on the two storage words, keeping the carry exact up to INT64_MAX.
__mlu_func__ void increment(std::int64_t *step) {
  __nram__ unsigned words[2];
  __memcpy(words, step, 8, GDRAM2NRAM);
  if (++words[0] == 0) ++words[1];
  __memcpy(step, words, 8, NRAM2GDRAM);
}

__mlu_func__ float time_value(const std::int64_t *step) {
  __nram__ unsigned words[2];
  __memcpy(words, step, 8, GDRAM2NRAM);
  return float(words[1]) * 0x1p32f + float(words[0]);
}

// A single owner for each step. Queue order publishes the new values to
// all tasks before any striped update, even across independent clusters.
__mlu_global__ void advance(AdamwBatch batch) {
  increment(batch.shards[taskId].step);
}

__mlu_func__ float correction(float t, float first, float second, float log_beta) {
  if (first == 1.f || t == 1.f) return first;
  if (t == 2.f) return second;
  return -__cn_scalar_expm1_f32(t * log_beta);
}

// Separate slots for the previous output, current computation and next
// input let both DMA directions overlap arithmetic without aliasing.
struct Tile {
  float w[tile], m[tile], v[tile];
  BF buf[tile];
};

__mlu_func__ void load(Tile &x, const AdamwBatch::Shard &s, int i, int n) {
  if (n % 64) {
    const int tail = n & ~63;
    __bang_write_value(x.buf + tail, 64, BF(0.f));
    __bang_write_value(x.w + tail, 64, 0.f);
    __bang_write_value(x.m + tail, 64, 0.f);
    __bang_write_value(x.v + tail, 64, 0.f);
    __sync();
  }
  __memcpy_async(x.buf, static_cast<const BF *>(s.grad) + i, n * sizeof(BF), GDRAM2NRAM);
  __memcpy_async(x.w, s.master + i, n * sizeof(float), GDRAM2NRAM);
  __memcpy_async(x.m, s.m + i, n * sizeof(float), GDRAM2NRAM);
  __memcpy_async(x.v, s.v + i, n * sizeof(float), GDRAM2NRAM);
}

__mlu_func__ void store(const Tile &x, const AdamwBatch::Shard &s, int i, int n) {
  __memcpy_async(s.m + i, x.m, n * sizeof(float), NRAM2GDRAM);
  __memcpy_async(s.v + i, x.v, n * sizeof(float), NRAM2GDRAM);
  __memcpy_async(s.master + i, x.w, n * sizeof(float), NRAM2GDRAM);
  __memcpy_async(static_cast<BF *>(s.param) + i, x.buf, n * sizeof(BF), NRAM2GDRAM);
}

template<bool single_owner>
__mlu_global__ void update(AdamwBatch batch) {
  if (__is_mpu()) return;
  __nram__ float g[tile], tmp[tile], aux[tile];
  __nram__ Tile slots[single_owner ? 1 : 3];
  for (int j = single_owner ? taskId : 0; j < batch.count; j += single_owner ? taskDim : 1) {
    const auto &s = batch.shards[j];
    const int width = (s.n + taskDim * 64 - 1) / (taskDim * 64) * 64;
    const int block = single_owner ? s.n : (width < tile ? width : tile);
    int offset = single_owner ? 0 : taskId * block;
    if (offset >= s.n) continue;
    const int stride = taskDim * block;
    int n = s.n - offset < block ? s.n - offset : block;
    load(slots[0], s, offset, n);
    if constexpr (single_owner) increment(s.step);
    const float t = time_value(s.step);
    const float rate = __cn_scalar_div_f32_rn(batch.lr,
        correction(t, batch.a, batch.second1, batch.log1));
    const float scale = __cn_scalar_sqrt_f32(correction(t, batch.b, batch.second2, batch.log2));
    __sync();
    int slot = 0;
    for (;;) {
      const int next = slot == 2 ? 0 : slot + 1;
      const int left = s.n - offset - stride;
      const int ahead = left < block ? left : block;
      if constexpr (!single_owner) {
        if (ahead > 0) load(slots[next], s, offset + stride, ahead);
      }
      auto *w = slots[slot].w;
      auto *m = slots[slot].m;
      auto *v = slots[slot].v;
      auto *buf = slots[slot].buf;
      const int padded = (n + 63) & ~63;
      __bang_bfloat162float(g, buf, padded);
      __bang_mul_scalar(w, w, batch.decay, padded);
      __bang_mul_scalar(m, m, batch.beta1, padded);
      __bang_mul_scalar(tmp, g, batch.a, padded);
      __bang_add(m, m, tmp, padded);
      __bang_mul_scalar(v, v, batch.beta2, padded);
      // Square first unless |g| >= 2^64, when only the scaled square may
      // fit in FP32. A bitwise blend avoids arithmetic on unselected NaNs.
      __bang_mul(tmp, g, g, padded);
      __bang_mul_scalar(tmp, tmp, batch.b, padded);
      __bang_mul_scalar(aux, g, batch.b, padded);
      __bang_mul(aux, aux, g, padded);
      __bang_abs(g, g, padded);
      auto *mask = reinterpret_cast<unsigned *>(g);
      auto *large = reinterpret_cast<unsigned *>(aux);
      auto *square = reinterpret_cast<unsigned *>(tmp);
      __bang_ge_scalar(mask, mask, 0x5f800000u, padded);
      __bang_bxor(large, large, square, padded);
      __bang_mul(large, large, mask, padded);
      __bang_bxor(square, square, large, padded);
      __bang_add(v, v, tmp, padded);
      __cn_vector_sqrt_f32(padded, tmp, v);
      __cn_vector_div_scalar_f32_rn(padded, tmp, tmp, scale);
      __bang_add_scalar(tmp, tmp, batch.eps, padded);
      __bang_mul_scalar(g, m, rate, padded);
      __cn_vector_div_f32_rn(padded, g, g, tmp);
      __bang_sub(w, w, g, padded);
      __bang_float2bfloat16_rn(buf, w, padded);
      // Match pack_bf16 even when CNCC preserves a NaN payload.
      using Word = unsigned short;
      auto *raw = reinterpret_cast<Word *>(buf);
      auto *nan = reinterpret_cast<Word *>(tmp);
      auto *delta = nan + tile;
      __bang_band_scalar(nan, raw, Word(0x7fff), padded);
      __bang_gt_scalar(nan, nan, Word(0x7f80), padded);
      __bang_bxor_scalar(delta, raw, Word(0x7fc0), padded);
      __bang_mul(delta, delta, nan, padded);
      __bang_bxor(raw, raw, delta, padded);
      __sync();
      store(slots[slot], s, offset, n);
      if (ahead <= 0) break;
      offset += stride;
      slot = next;
      n = ahead;
    }
    __sync();
  }
}
} // namespace

void launch_bang_adamw_cast(AdamwBatch batch, cnrtQueue_t queue) {
  bool small = true;
  for (int i = 0; i < batch.count; ++i) small &= batch.shards[i].n <= tile;
  const cnrtDim3_t owners = {unsigned(batch.count), 1, 1};
  check_bang_launch();
  if (small) {
    update<true><<<owners, cnrtFuncTypeBlock, queue>>>(batch);
  } else {
    advance<<<owners, cnrtFuncTypeBlock, queue>>>(batch);
    check_bang_launch();
    const cnrtDim3_t grid = {4, 16, 1};
    update<false><<<grid, cnrtFuncTypeUnion1, queue>>>(batch);
  }
  check_bang_launch();
}
#else
#include <infini/ops/contracts/multi_tensor_adamw_cast.h>
namespace {
struct FusedAdamw final : sdk::Implementation<contracts::MultiTensorAdamwCast> {
  bool capture_safe() const override { return false; }
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    unsigned long long id;
    if (ctx.device.type() != Device::Type::kCambricon || !active_queue(ctx) ||
        cnrtQueueGetId(static_cast<cnrtQueue_t>(ctx.stream), &id) != cnrtSuccess)
      return Support::No("AdamW requires a live queue on the active MLU");
    for (double x : {v.lr, v.beta1, v.beta2, v.eps})
      if (x && x < 0x1p-126) return Support::No("subnormal AdamW coefficients");
    if (!std::isfinite(float(v.lr / (1. - v.beta1))))
      return Support::No("AdamW rate exceeds FP32");
    for (const auto &t : a.grad)
      if (t.numel() > INT32_MAX / 2) return Support::No("AdamW shard exceeds index range");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    AdamwBatch batch{};
    batch.lr = float(v.lr);
    batch.decay = float(1. - v.lr * v.wd);
    batch.beta1 = float(v.beta1);
    batch.beta2 = float(v.beta2);
    batch.eps = float(v.eps);
    batch.a = float(1. - v.beta1);
    batch.b = float(1. - v.beta2);
    batch.second1 = float((1. - v.beta1) * (1. + v.beta1));
    batch.second2 = float((1. - v.beta2) * (1. + v.beta2));
    batch.log1 = v.beta1 ? float(std::log(v.beta1)) : -INFINITY;
    batch.log2 = v.beta2 ? float(std::log(v.beta2)) : -INFINITY;
    auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    for (std::size_t i = 0; i < a.grad.size(); ++i) {
      batch.shards[batch.count++] = {
          a.grad[i].data(), static_cast<float *>(output_of(a.master[i])),
          static_cast<float *>(output_of(a.m[i])), static_cast<float *>(output_of(a.v[i])),
          static_cast<std::int64_t *>(output_of(a.step[i])), output_of(a.param[i]),
          int(a.grad[i].numel())};
      if (batch.count == AdamwBatch::capacity || i + 1 == a.grad.size()) {
        launch_bang_adamw_cast(batch, queue);
        batch.count = 0;
      }
    }
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(VARIANT, FusedAdamw)
