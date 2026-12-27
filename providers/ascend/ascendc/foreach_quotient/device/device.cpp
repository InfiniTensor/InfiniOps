#include "kernel_operator.h"

using namespace AscendC;

// Keep the entire 24 x 24 product and an aligned addend on the scalar unit.
// Bit 49 denotes one at the shared exponent. Alignment jams all discarded
// bits into the low bit, retaining enough information for one final rounding.
namespace {
union FloatBits { float f; uint32_t u; };
__aicore__ inline uint64_t shift_sticky(uint64_t m, int shift) {
  if (shift == 0) return m;
  if (shift >= 64) return m != 0;
  return (m >> shift) | ((m << (64 - shift)) != 0);
}

__aicore__ inline uint32_t exact_fma_bits(uint32_t a, uint32_t b, uint32_t c) {
  constexpr uint32_t sign = 1u << 31, inf = 0x7f800000u, nan = 0x7fc00000u;
  constexpr uint32_t unit = 1u << 23;
  constexpr uint64_t one = uint64_t(1) << 49;
  uint32_t ps = (a ^ b) & sign, cs = c & sign;
  a &= ~sign;
  b &= ~sign;
  c &= ~sign;
  if (a >= inf || b >= inf || c >= inf) {
    if (a > inf || b > inf || c > inf) return nan;
    if (a == inf || b == inf)
      return (!a || !b || (c == inf && ps != cs)) ? nan : ps | inf;
    return cs | c;
  }
  if (!a || !b) return c ? cs | c : ps & cs;
  int pe = (a < unit ? 1 : int(a >> 23)) + (b < unit ? 1 : int(b >> 23)) - 127;
  int ce = c < unit ? 1 : int(c >> 23);
  uint64_t p = uint64_t((a & (unit - 1)) | (a >= unit ? unit : 0)) *
               uint64_t((b & (unit - 1)) | (b >= unit ? unit : 0)) << 3;
  uint64_t z = uint64_t((c & (unit - 1)) | (c >= unit ? unit : 0)) << 26;
  if (p >= (one << 1)) { p >>= 1; ++pe; }
  while (p < one) { p <<= 1; --pe; }
  if (z) {
    while (z < one) { z <<= 1; --ce; }
    if (pe < ce || (pe == ce && p < z)) {
      uint64_t t = p; p = z; z = t;
      int e = pe; pe = ce; ce = e;
      uint32_t s = ps; ps = cs; cs = s;
    }
    z = shift_sticky(z, pe - ce);
    p = ps == cs ? p + z : p - z;
    if (!p) return 0;
    if (p >= (one << 1)) { p = shift_sticky(p, 1); ++pe; }
    while (p < one && pe > 1) { p <<= 1; --pe; }
  }
  if (pe >= 255) return ps | inf;
  p = shift_sticky(p, 23 + (pe < 1 ? 1 - pe : 0));
  // Round the three guard bits to nearest even, including subnormals.
  const uint32_t rounded = uint32_t((p + 3 + ((p >> 3) & 1)) >> 3);
  return ps | ((uint32_t(pe > 1 ? pe - 1 : 0) << 23) + rounded);
}

__aicore__ inline float exact_fma(float a, float b, float c) {
  FloatBits x, y, z;
  x.f = a; y.f = b; z.f = c;
  z.u = exact_fma_bits(x.u, y.u, z.u);
  return z.f;
}
} // namespace

// The 910B2C vector Div and Axpy instructions differ from direct FP32
// division and single-rounding accumulation. Use the scalar unit on UB
// tiles, including the final short tile, with no host readback.
extern "C" __global__ __aicore__ void infini_foreach_quotient(
    GM_ADDR self, GM_ADDR other, GM_ADDR third, float alpha, int64_t count, int32_t inputs,
    int32_t fused_product) {
  constexpr int tile = 1024;
  TPipe pipe;
  TBuf<TPosition::VECCALC> storage;
  pipe.InitBuffer(storage, 3 * tile * sizeof(float));
  auto output = storage.Get<float>();
  auto numerator = output[tile];
  auto denominator = output[2 * tile];
  GlobalTensor<float> dst, lhs, rhs;
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(self));
  if (inputs >= 2)
    lhs.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(other));
  if (inputs == 3)
    rhs.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(third));
  for (int64_t offset = GetBlockIdx() * tile; offset < count; offset += GetBlockNum() * tile) {
    const int n = count - offset < tile ? static_cast<int>(count - offset) : tile;
    DataCopyExtParams copy{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
    DataCopyPadExtParams<float> pad{false, 0, 0, 0};
    DataCopyPad(output, dst[offset], copy, pad);
    if (inputs >= 2)
      DataCopyPad(numerator, lhs[offset], copy, pad);
    if (inputs == 3)
      DataCopyPad(denominator, rhs[offset], copy, pad);
    PipeBarrier<PIPE_ALL>();
    for (int i = 0; i < n; ++i) {
      const float value = output.GetValue(i);
      if (fused_product) {
        output.SetValue(i, exact_fma(numerator.GetValue(i), denominator.GetValue(i), value));
      } else if (inputs >= 2) {
        const float term = inputs == 3 ? numerator.GetValue(i) / denominator.GetValue(i)
                                       : numerator.GetValue(i);
        output.SetValue(i, alpha * term + value);
      } else {
        output.SetValue(i, value / alpha);
      }
    }
    PipeBarrier<PIPE_ALL>();
    DataCopyPad(dst[offset], output, copy);
    PipeBarrier<PIPE_ALL>();
  }
}
