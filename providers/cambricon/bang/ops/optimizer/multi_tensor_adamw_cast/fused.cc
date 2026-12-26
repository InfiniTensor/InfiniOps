#include "../../real.h"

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
  bang_fp64::Bits exact_lr, exact_decay, exact_beta1, exact_beta2, exact_eps;
  bool wide;
  float lr, decay, beta1, beta2, eps;
  float a, b, second1, second2, log1, log2;
};
static_assert(sizeof(AdamwBatch) < 2048);
void launch_bang_adamw_cast(AdamwBatch, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
using BF = __bang_bfloat16;
constexpr int tile = 8192;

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

// The ordinary path rounds each state in FP32. For rare underflow or
// overflow, use the existing BANG binary64 helpers before the in-place
// stores. The original values in GDRAM are still live for this tile.
__mlu_func__ void recover(const AdamwBatch &batch, const AdamwBatch::Shard &s,
                          int i, float t, float bias1, float bias2, float rate,
                          float divisor, float &w, float &m, float &v) {
  using namespace bang_fp64;
  const float grad = unpack_bf16(static_cast<const unsigned short *>(s.grad)[i]);
  const auto g = widen(grad);
  const auto old_w = widen(s.master[i]);
  const auto lr = scalar(batch.exact_lr);
  const auto decay = scalar(batch.exact_decay);
  const auto b1 = scalar(batch.exact_beta1), b2 = scalar(batch.exact_beta2);
  const auto a = sum(one(), negate(b1)), b = sum(one(), negate(b2));
  const auto c1 = t == 1.f ? a : widen(bias1);
  const auto c2 = t == 1.f ? b : widen(bias2);
  const auto first = sum(product(b1, widen(s.m[i])), product(a, g));
  if (batch.wide || (v < 0x1p-126f && (grad != 0.f || (s.v[i] != 0.f && batch.beta2 != 0.f)))) {
    const auto second = sum(product(b2, widen(s.v[i])), product(product(b, g), g));
    const auto denom = sum(root(divide(second, c2)), scalar(batch.exact_eps));
    const auto delta = divide(divide(product(lr, first), c1), denom);
    w = narrow(sum(product(decay, old_w), negate(delta)));
    m = narrow(first);
    v = narrow(second);
  } else if (fabsf(m) < 0x1p-126f && (grad != 0.f || (s.m[i] != 0.f && batch.beta1 != 0.f))) {
    const auto delta = divide(divide(product(lr, first), widen(bias1)), widen(divisor));
    const auto factor = fabsf(w) < INFINITY ? widen(batch.decay) : decay;
    w = narrow(sum(product(factor, old_w), negate(delta)));
  } else if (!(fabsf(w) < INFINITY)) {
    const auto delta = divide(divide(product(lr, widen(m)), widen(bias1)), widen(divisor));
    w = narrow(sum(product(decay, old_w), negate(delta)));
  } else if (fabsf(rate * m) < 0x1p-126f && m != 0.f && batch.lr != 0.f) {
    const auto delta = divide(product(widen(rate), widen(m)), widen(divisor));
    w = narrow(product(widen(batch.decay), old_w)) - narrow(delta);
  }
}

template<bool single_owner>
__mlu_global__ void update(AdamwBatch batch) {
  if (__is_mpu()) return;
  __nram__ float g[tile], tmp[tile], aux[tile];
  __nram__ unsigned first[tile], second[tile];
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
    const float bias1 = correction(t, batch.a, batch.second1, batch.log1);
    const float bias2 = correction(t, batch.b, batch.second2, batch.log2);
    const float rate = __cn_scalar_div_f32_rn(batch.lr, bias1);
    const float scale = __cn_scalar_sqrt_f32(bias2);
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
      // Keep ordinary all-zero lanes off the slow path, including padding.
      auto *grad = reinterpret_cast<unsigned *>(g);
      __bang_bor(first, grad, reinterpret_cast<unsigned *>(m), padded);
      __bang_bor(second, grad, reinterpret_cast<unsigned *>(v), padded);
      __bang_mul_scalar(w, w, batch.decay, padded);
      __bang_mul_scalar(m, m, batch.beta1, padded);
      __bang_mul_scalar(tmp, g, batch.a, padded);
      __bang_add(m, m, tmp, padded);
      __bang_mul_scalar(v, v, batch.beta2, padded);
      // Square first unless |g| >= 2^64, when only the scaled square may
      // fit in FP32. A bitwise blend avoids arithmetic on unselected NaNs.
      __bang_mul(tmp, g, g, padded);
      __bang_mul_scalar(tmp, tmp, batch.b, padded);
      __bang_abs(aux, g, padded);
      __bang_ge_scalar(aux, aux, 0x1p64f, padded);
      auto *large = reinterpret_cast<unsigned *>(aux);
      if (__bang_count(aux, padded)) {
        __bang_mul_scalar(aux, g, batch.b, padded);
        __bang_mul(aux, aux, g, padded);
        __bang_abs(g, g, padded);
        auto *mask = reinterpret_cast<unsigned *>(g);
        auto *square = reinterpret_cast<unsigned *>(tmp);
        __bang_ge_scalar(mask, mask, 0x5f800000u, padded);
        __bang_bxor(large, large, square, padded);
        __bang_mul(large, large, mask, padded);
        __bang_bxor(square, square, large, padded);
      }
      __bang_add(v, v, tmp, padded);
      __cn_vector_sqrt_f32(padded, tmp, v);
      __cn_vector_div_scalar_f32_rn(padded, tmp, tmp, scale);
      __bang_add_scalar(tmp, tmp, batch.eps, padded);
      __bang_mul_scalar(g, m, rate, padded);
      __bang_band_scalar(large, reinterpret_cast<unsigned *>(v), 0x7fffffffu, padded);
      __bang_lt_scalar(large, large, 0x00800000u, padded);
      __bang_mul(second, second, large, padded);
      auto *small = rate > 1.f || rate == 0.f ? reinterpret_cast<unsigned *>(m) : grad;
      __bang_band_scalar(large, small, 0x7fffffffu, padded);
      __bang_lt_scalar(large, large, 0x00800000u, padded);
      __bang_mul(first, first, large, padded);
      __bang_bor(first, first, second, padded);
      __cn_vector_div_f32_rn(padded, g, g, tmp);
      __bang_sub(w, w, g, padded);
      __bang_band_scalar(large, reinterpret_cast<unsigned *>(w), 0x7fffffffu, padded);
      __bang_ge_scalar(large, large, 0x7f800000u, padded);
      __bang_bor(first, first, large, padded);
      __bang_band_scalar(first, first, 0x7fffffffu, padded);
      __bang_gt_scalar(first, first, 0u, padded);
      __bang_mul_scalar(first, first, 0x3f800000u, padded);
      const bool exceptional = batch.wide || __bang_count(reinterpret_cast<float *>(first), padded);
      if (exceptional) {
        for (int k = 0; k < n; ++k)
          if (batch.wide || first[k])
            recover(batch, s, offset + k, t, bias1, bias2, rate, tmp[k], w[k], m[k], v[k]);
      }
      __bang_float2bfloat16_rn(buf, w, padded);
      if (exceptional) {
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
      }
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
#include <infini/rt/extensions.h>
namespace {
struct FusedAdamw final : sdk::Implementation<contracts::MultiTensorAdamwCast> {
  bool capture_safe() const override { return false; }
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (ctx.device.type() != Device::Type::kCambricon || !active_queue(ctx))
      return Support::No("AdamW requires an active MLU queue");
    namespace rt = infini::rt::runtime;
    auto owner = rt::CurrentGraphContext(static_cast<cnrtQueue_t>(ctx.stream));
    if (!owner.valid() || owner.scope != rt::GraphContext::Scope::Native || owner.device != ctx.device)
      return Support::No("AdamW requires a queue owned by the current MLU context");
    for (const auto &t : a.grad)
      if (t.numel() > INT32_MAX / 2) return Support::No("AdamW shard exceeds index range");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    AdamwBatch batch{};
    batch.exact_lr = bits_of(v.lr);
    batch.exact_decay = bits_of(1. - v.lr * v.wd);
    batch.exact_beta1 = bits_of(v.beta1);
    batch.exact_beta2 = bits_of(v.beta2);
    batch.exact_eps = bits_of(v.eps);
    batch.wide = !std::isfinite(float(v.lr / (1. - v.beta1)));
    for (double x : {v.lr, v.beta1, v.beta2, v.eps})
      batch.wide |= x && x < 0x1p-126;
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
