#include "../../numeric.h"

struct BangSoftmax {
  BangArray input, out;
  int rows, width, inner;
};
void launch_bang_softmax_mixed(BangSoftmax, cnrtQueue_t);

#ifdef INFINIOPS_BANG_DEVICE
namespace {
// MLU590 has no scalar FP64 arithmetic. Keep a nonoverlapping residual
// for each rounded FP32 value on the FP64-output path. A final bitwise
// normalization packs the pair directly into the destination storage.
struct Pair { float hi, lo; };

__mlu_func__ Pair two_sum(float x, float y) {
  const float z = x + y;
  const float dy = z - x;
  return {z, (x - (z - dy)) + (y - dy)};
}
__mlu_func__ Pair plus(Pair x, Pair y) {
  const auto z = two_sum(x.hi, y.hi);
  return two_sum(z.hi, z.lo + (x.lo + y.lo));
}
__mlu_func__ Pair times(Pair x, Pair y) {
  const float p = x.hi * y.hi;
  return two_sum(p, fmaf(x.hi, y.hi, -p) + (x.lo * y.hi + x.hi * y.lo));
}
__mlu_func__ Pair ratio(Pair x, Pair y) {
  const float q = x.hi / y.hi;
  return two_sum(q, (fmaf(-q, y.hi, x.hi) + (x.lo - q * y.lo)) / y.hi);
}

union FloatBits { float value; unsigned bits; };
__mlu_func__ float power_of_two(int exponent) {
  FloatBits result;
  result.bits = unsigned(exponent + 127) << 23;
  return result.value;
}

// Compute exp(x-peak) as a mantissa times 2^-shift. Reducing by the
// nearest multiple of ln(2) bounds the polynomial argument by ln(2)/2.
__mlu_func__ Pair scaled_exp(float x, float peak, int &shift) {
  if (x - peak < -746.f) { shift = 0; return {0.f, 0.f}; }
  shift = int((peak - x) * 1.44269504089f + 0.5f);
  const Pair ln2{0.6931471824645996f, -1.904654323148236e-9f};
  const Pair r = plus(two_sum(x, -peak), times({float(shift), 0.f}, ln2));
  Pair result{1.f, 0.f};
  for (int j = 15; j >= 1; --j)
    result = plus({1.f, 0.f}, ratio(times(result, r), {float(j), 0.f}));
  return result;
}

__mlu_func__ void store_probability(unsigned *dst, Pair x, int shift) {
  if (x.hi == 0.f) { dst[0] = 0; dst[1] = 0; return; }
  FloatBits bits;
  bits.value = x.hi;
  const int power = int(bits.bits >> 23) - 127;
  const unsigned fraction = bits.bits & 0x7fffffU;
  // Below an exact binade boundary the spacing is half as large.
  const int scale = 52 - power + (fraction == 0 && x.lo < 0.f ? 1 : 0);
  const int correction = int(x.lo * power_of_two(scale));
  unsigned low = fraction << 29;
  unsigned high = (unsigned(power + 1023) << 20) | (fraction >> 3);
  const unsigned corrected = low + unsigned(correction);
  if (correction < 0 && corrected > low) --high;
  if (correction > 0 && corrected < low) ++high;
  low = corrected;
  const int exponent = int(high >> 20) - shift;
  high &= 0xfffffU;
  if (exponent > 0) {
    high |= unsigned(exponent) << 20;
  } else {
    high |= 1U << 20;
    for (int i = 0; i <= -exponent; ++i) {
      low = (low >> 1) | (high << 31);
      high >>= 1;
    }
  }
  dst[0] = low;
  dst[1] = high;
}

__mlu_func__ void wide_row(const BangSoftmax &a, int base, float peak) {
  Pair sum{0.f, 0.f};
  const bool finite = peak > -INFINITY && peak < INFINITY;
  if (finite) {
    for (int j = 0; j < a.width; ++j) {
      int shift = 0;
      const Pair p = scaled_exp(load(a.input, base + j * a.inner), peak, shift);
      // At most 2^22 terms, and the largest term is one. The tail
      // below 2^-80 cannot affect the denominator at pair precision.
      if (shift <= 80) sum = plus(sum, times(p, {power_of_two(-shift), 0.f}));
    }
  }
  for (int j = 0; j < a.width; ++j) {
    const int i = base + j * a.inner;
    auto *dst = static_cast<unsigned *>(a.out.data) + 2 * physical(a.out, i);
    if (!finite) { dst[0] = 0; dst[1] = 0x7ff80000U; continue; }
    int shift = 0;
    const Pair p = scaled_exp(load(a.input, i), peak, shift);
    store_probability(dst, ratio(p, sum), shift);
  }
}

// Honor the public rounding order before the maximum and exponential.
__mlu_func__ float rounded(const BangSoftmax &a, int p) {
  return round_storage(load(a.input, p), a.out.type);
}
__mlu_global__ void compute(BangSoftmax a) {
  for (int i = taskId; i < a.rows; i += taskDim) {
    const int base = i / a.inner * a.width * a.inner + i % a.inner;
    float peak = -INFINITY;
    for (int j = 0; j < a.width; ++j) {
      const float v = rounded(a, base + j * a.inner);
      if (v > peak || v != v) peak = v;
    }
    if (a.out.type == kBangF64) {
      wide_row(a, base, peak);
      continue;
    }
    float sum = 0.f;
    for (int j = 0; j < a.width; ++j)
      sum += expf(rounded(a, base + j * a.inner) - peak);
    for (int j = 0; j < a.width; ++j) {
      const int p = base + j * a.inner;
      const float y = expf(rounded(a, p) - peak) / sum;
      store(a.out, p, y);
    }
  }
}
} // namespace
void launch_bang_softmax_mixed(BangSoftmax a, cnrtQueue_t queue) {
  const cnrtDim3_t grid = {4, 8, 1};
  compute<<<grid, cnrtFuncTypeUnion1, queue>>>(a);
  check_bang_launch();
}
#else
#include <infini/ops/contracts/softmax.h>
namespace {
struct Native final : Numeric<contracts::Softmax> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!floating(a.input) || !a.out.ndim() || a.input.dtype() == a.out.dtype())
      return Support::No("requires FP16/BF16/FP32 input with a distinct floating output");
    return domain(ctx, a, false);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    const int axis = v.dim < 0 ? int(a.out.ndim()) + v.dim : v.dim;
    const int width = a.out.size(axis);
    int inner = 1;
    for (int i = axis + 1; i < int(a.out.ndim()); ++i) inner *= a.out.size(i);
    launch_bang_softmax_mixed({array_of(a.input), array_of(a.out), int(a.out.numel()) / width, width, inner},
        static_cast<cnrtQueue_t>(ctx.stream));
  }
};
} // namespace
#endif
INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
