#pragma once
#include <bang.h>

namespace {
// One token per task. The caller bounds H <= 32, R <= 256 and ensures
// H * R / 2 is a multiple of 64. DMA strides are bytes, view strides elements.
struct RopeTile {
  using Word = __bang_bfloat16;
  static constexpr int capacity = 32 * 128;
  Word raw[capacity];
  float x[capacity], y[capacity], left[capacity], right[capacity];
  float cosine[128], sine[128];

  __mlu_func__ void phase(float *dst, const void *src, int pairs, bool fp32) {
    if (fp32) {
      __memcpy(dst, src, pairs * sizeof(float), GDRAM2NRAM);
    } else {
      __memcpy(raw, src, pairs * sizeof(Word), GDRAM2NRAM);
      __bang_bfloat162float(dst, raw, pairs);
    }
  }

  // The separate-table scalar packer canonicalizes NaNs. The pinned
  // packed-cache kernel uses the hardware encoding. x and y are dead now.
  template<bool canonical>
  __mlu_func__ void pack(const float *src, int n) {
    __bang_float2bfloat16_rn(raw, src, n);
    if constexpr (canonical) {
      using Bits = unsigned short;
      auto *words = reinterpret_cast<Bits *>(raw);
      auto *mask = reinterpret_cast<Bits *>(x);
      auto *delta = reinterpret_cast<Bits *>(y);
      __bang_band_scalar(mask, words, Bits(0x7fff), n);
      __bang_gt_scalar(mask, mask, Bits(0x7f80), n);
      __bang_bxor_scalar(delta, words, Bits(0x7fc0), n);
      __bang_mul(delta, delta, mask, n);
      __bang_bxor(words, words, delta, n);
    }
  }

  template<bool canonical>
  __mlu_func__ void rotate(const Word *src, Word *dst, int heads, int pairs,
                           int in_stride, int out_stride) {
    const int n = heads * pairs;
    const int bytes = pairs * sizeof(Word);
    __memcpy(raw, src, bytes, GDRAM2NRAM, bytes, in_stride * 2, heads - 1);
    __bang_bfloat162float(x, raw, n);
    __memcpy(raw, src + pairs, bytes, GDRAM2NRAM, bytes, in_stride * 2, heads - 1);
    __bang_bfloat162float(y, raw, n);

    __bang_cycle_mul(left, x, cosine, n, pairs);
    __bang_cycle_mul(right, y, sine, n, pairs);
    __bang_sub(left, left, right, n);
    __bang_cycle_mul(right, y, cosine, n, pairs);
    __bang_cycle_mul(x, x, sine, n, pairs);
    __bang_add(right, right, x, n);

    pack<canonical>(left, n);
    __memcpy(dst, raw, bytes, NRAM2GDRAM, out_stride * 2, bytes, heads - 1);
    pack<canonical>(right, n);
    __memcpy(dst + pairs, raw, bytes, NRAM2GDRAM, out_stride * 2, bytes, heads - 1);
  }
};
} // namespace
