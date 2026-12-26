#pragma once
#include <bang.h>

namespace {
namespace sqrt_detail {
template<int tile, bool scale>
__mlu_func__ void refine(float *output, const float *input) {
  // Interleave independent vectors to cover reciprocal-square-root latency.
  // The rounded product root*root alone loses the low bits needed to
  // decide the rounding of root + (x - root*root) / (2*root).
  constexpr int lanes = 6;
  static_assert(tile % (lanes * 64) == 0);
  asm("vv.begin;");
  for (int i = 0; i < tile; i += lanes * 64) {
    vv_float x[lanes], inv[lanes], root[lanes], hi[lanes], lo[lanes], error[lanes];
#define SQRT_VECTORS _Pragma("unroll") for (int j = 0; j < lanes; ++j)
    SQRT_VECTORS __vv_load(x[j], input + i + j * 64);
    // Reductions can ignore isolated NaNs. Do not overwrite their payloads.
    vv_bool active[lanes];
    if constexpr (scale) {
      SQRT_VECTORS __vv_setp_ne(active[j], x[j], 0.f);
      SQRT_VECTORS __vv_mul_m(x[j], x[j], 0x1p64f, active[j]);
    } else {
      SQRT_VECTORS __vv_setp_eq(active[j], x[j], x[j]);
    }
    SQRT_VECTORS __vv_recipsqrt(inv[j], x[j]);
    SQRT_VECTORS __vv_mul(root[j], inv[j], x[j]);
    SQRT_VECTORS __vv_mulh(hi[j], root[j], root[j]);
    SQRT_VECTORS __vv_mull(lo[j], root[j], root[j]);
    SQRT_VECTORS __vv_mul(inv[j], inv[j], 0.5f);
    SQRT_VECTORS __vv_sub(error[j], x[j], hi[j]);
    SQRT_VECTORS __vv_sub(error[j], error[j], lo[j]);
    SQRT_VECTORS __vv_fma_m(x[j], inv[j], error[j], root[j], active[j]);
    if constexpr (scale) {
      SQRT_VECTORS __vv_mul_m(x[j], x[j], 0x1p-32f, active[j]);
    }
    SQRT_VECTORS __vv_store(output + i + j * 64, x[j]);
#undef SQRT_VECTORS
  }
  asm("vv.end;");
}

template<int tile>
__mlu_func__ bool sqrt_tile(float *output, float *input) {
  __nram__ float bounds[128];
  __bang_argmin(bounds, input, tile);
  __bang_argmax(bounds + 64, input, tile);
  if (bounds[0] >= 0x1p-90f && bounds[64] < 0x1p127f) {
    refine<tile, false>(output, input);
  } else if (bounds[0] >= 0.f && bounds[64] < 0x1p62f) {
    // Scale even the smallest subnormal to 2^-85 before squaring the
    // estimate. Powers of two preserve the mantissa and the sign of zero.
    refine<tile, true>(output, input);
  } else {
    __cn_vector_accurate_sqrt_f32(tile, output, input);
    return false;
  }
  return true;
}

} // namespace sqrt_detail
} // namespace
