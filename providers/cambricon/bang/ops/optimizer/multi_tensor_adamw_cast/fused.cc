#include "../../real.h"

struct AdamwBatch {
  static constexpr int capacity = 32;
  struct Shard {
    const void *grad;
    float *master, *m, *v;
    std::int64_t *step;
    void *param;
  } shards[capacity];
  // Keep the index array separate to avoid per-shard padding in the launch ABI.
  int sizes[capacity];
  static constexpr int window = 32;
  struct Coefficients { float rate, scale; } initial[window];
  int count;
  bang_fp64::Bits exact_lr, exact_decay, exact_beta1, exact_beta2, exact_eps;
  unsigned saturated1, saturated2;
  bool wide;
  float lr, decay, beta1, beta2, eps;
  float a, b;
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

// Outside the inline table, exponentiation by squaring uses the existing
// binary64 helpers. Keep the counter in words throughout, including beyond
// the range of exactly representable FP32 integers.
__mlu_func__ bang_fp64::Word bias(bang_fp64::Bits beta, unsigned lo, unsigned hi,
                                  unsigned saturated) {
  using namespace bang_fp64;
  if (saturated && (hi || lo >= saturated)) return one();
  auto power = scalar(beta), result = one();
  while (lo || hi) {
    if (lo & 1u) result = product(result, power);
    lo = (lo >> 1) | (hi << 31);
    hi >>= 1;
    if (lo || hi) power = product(power, power);
  }
  return sum(one(), negate(result));
}

// A nonzero bias is in [2^-53, 1]. Certify the FP32 root using
// its exact rounding interval. The two midpoints have at most 25
// significant bits, so their squares are exact in binary64. Keep
// a margin for the binary64 Newton iteration at a rounding boundary.
__mlu_func__ float bias_scale(bang_fp64::Word x) {
  using namespace bang_fp64;
  const float r = sqrtf(narrow(x));
  const auto y = widen(r);
  // Adjacent FP32 values are 2^29 binary64 encodings apart, even
  // across a power of two. Offset by half that distance on either side.
  const auto a = add_bits(y, {0xf0000000u, ~0u});
  const auto b = add_bits(y, {0x10000000u, 0});
  const auto lower = product(a, a);
  const auto upper = product(b, b);
  if (greater(x, add_bits(lower, {16, 0})) && greater(upper, add_bits(x, {16, 0})))
    return r;
  return narrow(root(x));
}

__mlu_func__ AdamwBatch::Coefficients coefficients(const AdamwBatch &batch,
                                                    unsigned lo, unsigned hi) {
  if (!hi && lo > 0 && lo <= AdamwBatch::window)
    return batch.initial[lo - 1];
  using namespace bang_fp64;
  const auto c1 = bias(batch.exact_beta1, lo, hi, batch.saturated1);
  const auto c2 = bias(batch.exact_beta2, lo, hi, batch.saturated2);
  const bool unit = c1.hi == one().hi && c1.lo == 0;
  return {unit ? batch.lr : narrow(divide(scalar(batch.exact_lr), c1)), bias_scale(c2)};
}

// A single owner for each step. Queue order publishes the new values to
// all tasks before any striped update, even across independent clusters.
__mlu_global__ void advance(AdamwBatch batch) {
  increment(batch.shards[taskId].step);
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
                          bang_fp64::Word c1, bang_fp64::Word c2,
                          int i, float rate, float divisor,
                          float &w, float &m, float &v) {
  using namespace bang_fp64;
  const float grad = unpack_bf16(static_cast<const unsigned short *>(s.grad)[i]);
  const auto g = widen(grad);
  const auto old_w = widen(s.master[i]);
  const auto lr = scalar(batch.exact_lr);
  const auto decay = scalar(batch.exact_decay);
  const auto b1 = scalar(batch.exact_beta1), b2 = scalar(batch.exact_beta2);
  const auto a = sum(one(), negate(b1)), b = sum(one(), negate(b2));
  const auto first = sum(product(b1, widen(s.m[i])), product(a, g));
  // A nonfinite lerp may be spurious (overflowing grad - m or inf - inf).
  // Rebuild both moments from the untouched inputs. A finite gradient can
  // also overflow its FP32 square even when the scaled square fits. Use
  // the wide second moment for this update before rounding it for storage.
  if (batch.wide || !(fabsf(m) < INFINITY) || !(fabsf(v) < INFINITY) ||
      (v < 0x1p-126f && (grad != 0.f || (s.v[i] != 0.f && batch.beta2 != 0.f)))) {
    const auto second = sum(product(b2, widen(s.v[i])), product(product(b, g), g));
    const auto denom = sum(root(divide(second, c2)), scalar(batch.exact_eps));
    const auto delta = divide(divide(product(lr, first), c1), denom);
    w = narrow(sum(product(decay, old_w), negate(delta)));
    m = narrow(first);
    v = narrow(second);
  } else if (fabsf(m) < 0x1p-126f && (grad != 0.f || (s.m[i] != 0.f && batch.beta1 != 0.f))) {
    const auto delta = divide(divide(product(lr, first), c1), widen(divisor));
    const auto factor = fabsf(w) < INFINITY ? widen(batch.decay) : decay;
    w = narrow(sum(product(factor, old_w), negate(delta)));
  } else if (!(fabsf(w) < INFINITY)) {
    const auto delta = divide(divide(product(lr, widen(m)), c1), widen(divisor));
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
  // Shards often advance together. Reuse coefficients only within this
  // task and launch, after comparing both words of each live counter.
  unsigned last_lo = 0, last_hi = 0;
  AdamwBatch::Coefficients coeff{};
  for (int j = single_owner ? taskId : 0; j < batch.count; j += single_owner ? taskDim : 1) {
    const auto &s = batch.shards[j];
    const int length = batch.sizes[j];
    const int width = (length + taskDim * 64 - 1) / (taskDim * 64) * 64;
    const int block = single_owner ? length : (width < tile ? width : tile);
    int offset = single_owner ? 0 : taskId * block;
    if (offset >= length) continue;
    const int stride = taskDim * block;
    int n = length - offset < block ? length - offset : block;
    load(slots[0], s, offset, n);
    if constexpr (single_owner) increment(s.step);
    __nram__ unsigned words[2];
    __memcpy(words, s.step, 8, GDRAM2NRAM);
    if (words[0] != last_lo || words[1] != last_hi) {
      last_lo = words[0];
      last_hi = words[1];
      coeff = coefficients(batch, last_lo, last_hi);
    }
    const float rate = coeff.rate;
    const float scale = coeff.scale;
    __sync();
    int slot = 0;
    for (;;) {
      const int next = slot == 2 ? 0 : slot + 1;
      const int left = length - offset - stride;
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
      // A rounded lerp can cancel to exactly zero for ordinary gradients.
      // Reconstructing that zero in double would introduce a spurious update.
      // Below 2^-63 the square can underflow, so retain the recovery path.
      __bang_abs(aux, g, padded);
      auto *large = reinterpret_cast<unsigned *>(aux);
      __bang_lt_scalar(large, large, 0x20000000u, padded);
      __bang_mul(first, first, large, padded);
      __bang_mul_scalar(w, w, batch.decay, padded);
      // Match optimizer_scalar's three distinct FP32 roundings. At
      // weight one, use the direct expression to preserve infinite grads.
      if (batch.a == 1.f) {
        __bang_mul_scalar(m, m, batch.beta1, padded);
        __bang_add(m, m, g, padded);
      } else {
        __bang_sub(tmp, g, m, padded);
        if (batch.a < .5f) {
          __bang_mul_scalar(tmp, tmp, batch.a, padded);
          __bang_add(m, m, tmp, padded);
        } else {
          // Form each weight from its original double. Subtracting the
          // rounded complement from one can lose most of a small beta.
          __bang_mul_scalar(tmp, tmp, batch.beta1, padded);
          __bang_sub(m, g, tmp, padded);
        }
      }
      __bang_mul_scalar(v, v, batch.beta2, padded);
      __bang_mul(tmp, g, g, padded);
      __bang_mul_scalar(tmp, tmp, batch.b, padded);
      __bang_add(v, v, tmp, padded);
      __cn_vector_accurate_sqrt_f32(padded, tmp, v);
      __bang_div(tmp, tmp, scale, padded);
      __bang_add_scalar(tmp, tmp, batch.eps, padded);
      // The pointwise Addcdiv provider divides before multiplying.
      __bang_div(g, m, tmp, padded);
      __bang_mul_scalar(g, g, rate, padded);
      __bang_band_scalar(large, reinterpret_cast<unsigned *>(v), 0x7fffffffu, padded);
      __bang_lt_scalar(large, large, 0x00800000u, padded);
      __bang_mul(second, second, large, padded);
      auto *small = rate > 1.f || rate == 0.f ? reinterpret_cast<unsigned *>(m) : grad;
      __bang_band_scalar(large, small, 0x7fffffffu, padded);
      __bang_lt_scalar(large, large, 0x00800000u, padded);
      __bang_mul(first, first, large, padded);
      __bang_bor(first, first, second, padded);
      __bang_sub(w, w, g, padded);
      // Check the moments independently. An infinite denominator can
      // produce a finite master and hide an overflowing second moment.
      // Inspect bits so a NaN never escapes through an ordered comparison.
      for (int field = 0; field < 3; ++field) {
        auto *state = field == 0 ? w : field == 1 ? m : v;
        __bang_band_scalar(large, reinterpret_cast<unsigned *>(state), 0x7fffffffu, padded);
        __bang_ge_scalar(large, large, 0x7f800000u, padded);
        __bang_bor(first, first, large, padded);
      }
      __bang_band_scalar(first, first, 0x7fffffffu, padded);
      __bang_gt_scalar(first, first, 0u, padded);
      __bang_mul_scalar(first, first, 0x3f800000u, padded);
      const bool exceptional = batch.wide || __bang_count(reinterpret_cast<float *>(first), padded);
      if (exceptional) {
        // Exceptional lanes use the full binary64 biases from this
        // shard's live counter. Avoid a GDRAM read and two powers per lane.
        const auto c1 = bias(batch.exact_beta1, last_lo, last_hi, batch.saturated1);
        const auto c2 = bias(batch.exact_beta2, last_lo, last_hi, batch.saturated2);
        for (int k = 0; k < n; ++k)
          if (batch.wide || first[k])
            recover(batch, s, c1, c2, offset + k, rate, tmp[k], w[k], m[k], v[k]);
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
  // Stripe an isolated long tile across cores. In a list of short
  // shards the single-owner launch can already exploit that parallelism.
  bool small = batch.count > 1 || batch.sizes[0] <= tile / 2;
  for (int i = 0; i < batch.count; ++i) small &= batch.sizes[i] <= tile;
  const cnrtDim3_t owners = {unsigned(batch.count), 1, 1};
  check_bang_launch();
  if (small) {
    update<true><<<owners, cnrtFuncTypeBlock, queue>>>(batch);
  } else {
    advance<<<owners, cnrtFuncTypeBlock, queue>>>(batch);
    check_bang_launch();
    // One wave of 32 arithmetic cores avoids repeating software
    // coefficient arithmetic in a second wave.
    const cnrtDim3_t grid = {4, 8, 1};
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

  // Ordinary AdamW computes both scalars in host double before narrowing.
  // Cache the early steps where cancellation in 1 - beta**t matters most.
  // A plan binds attributes only. The live device counter selects the entry.
  AdamwBatch prepared{};
  FusedAdamw(const Context &, const Args &, const Attrs &v) {
    auto &batch = prepared;
    for (int i = 0; i < AdamwBatch::window; ++i) {
      const double t = i + 1;
      batch.initial[i] = {float(v.lr / (1. - std::pow(v.beta1, t))),
                          float(std::sqrt(1. - std::pow(v.beta2, t)))};
    }
    // Follow the same rounded squaring sequence as bias(). Once
    // beta^t is below half the spacing below one, the bias is exactly
    // one for every larger step. Zero disables the shortcut.
    auto saturated = [](double beta) {
      for (unsigned t = 1; t; t <<= 1) {
        if (beta < 0x1p-54) return t;
        beta *= beta;
      }
      return 0u;
    };
    batch.saturated1 = saturated(v.beta1);
    batch.saturated2 = saturated(v.beta2);
    batch.exact_lr = bits_of(v.lr);
    batch.exact_decay = bits_of(1. - v.lr * v.wd);
    batch.exact_beta1 = bits_of(v.beta1);
    batch.exact_beta2 = bits_of(v.beta2);
    batch.exact_eps = bits_of(v.eps);
    batch.wide = !std::isfinite(float(v.lr / (1. - v.beta1)));
    for (double x : {v.lr, v.beta1, v.beta2, v.eps})
      batch.wide |= x && x < 0x1p-126;
    // If the first bias reciprocal would round to one, multiplying the
    // rounded rate can still lose a full ULP of the final update.
    batch.wide |= v.beta1 > 0. && float(1. / (1. - v.beta1)) == 1.f;
    batch.lr = float(v.lr);
    batch.decay = float(1. - v.lr * v.wd);
    batch.beta1 = float(v.beta1);
    batch.beta2 = float(v.beta2);
    batch.eps = float(v.eps);
    batch.a = float(1. - v.beta1);
    batch.b = float(1. - v.beta2);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    auto batch = prepared;
    auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    for (std::size_t i = 0; i < a.grad.size(); ++i) {
      batch.sizes[batch.count] = int(a.grad[i].numel());
      batch.shards[batch.count++] = {
          a.grad[i].data(), static_cast<float *>(output_of(a.master[i])),
          static_cast<float *>(output_of(a.m[i])), static_cast<float *>(output_of(a.v[i])),
          static_cast<std::int64_t *>(output_of(a.step[i])), output_of(a.param[i])};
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
