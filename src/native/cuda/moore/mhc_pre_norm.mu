#include "mhc_pre_norm.cuh"
#include "mhc_pre_norm.h"

namespace infini::ops::mhc_detail {
void LaunchPreNorm(const float* mul, const float* squares, const float* scale,
                   const float* base, const void* residual, const void* weight,
                   void* out, float* post, float* comb, size_t tokens,
                   size_t hidden, int splits, float rms_eps, float hc_eps,
                   int iters, float norm_eps, musaStream_t stream,
                   uint8_t* packed, float* packed_scales) {
  if (packed && hidden == 4096 && tokens <= 32)
    PreNorm<32, 1024, true, true, true>
        <<<tokens * 2, 1024, hidden * sizeof(float), stream>>>(
            mul, squares, scale, base,
            static_cast<const __mt_bfloat16*>(residual),
            static_cast<const __mt_bfloat16*>(weight),
            static_cast<__mt_bfloat16*>(out), post, comb, tokens, hidden,
            rms_eps, hc_eps, iters, norm_eps, packed, packed_scales);
  else if (!packed && hidden == 4096 && splits == 32 && tokens <= 32 &&
           iters == 20)
    PreNorm<32, 1024, true, false, true>
        <<<tokens * 2, 1024, hidden * sizeof(float), stream>>>(
            mul, squares, scale, base,
            static_cast<const __mt_bfloat16*>(residual),
            static_cast<const __mt_bfloat16*>(weight),
            static_cast<__mt_bfloat16*>(out), post, comb, tokens, hidden,
            rms_eps, hc_eps, iters, norm_eps);
  else if (packed)
    PreNorm<32, 1024, true, true>
        <<<tokens + (tokens + 7) / 8, 1024, hidden * sizeof(float), stream>>>(
            mul, squares, scale, base,
            static_cast<const __mt_bfloat16*>(residual),
            static_cast<const __mt_bfloat16*>(weight),
            static_cast<__mt_bfloat16*>(out), post, comb, tokens, hidden,
            rms_eps, hc_eps, iters, norm_eps, packed, packed_scales);
  else if (splits == 32 && tokens <= 32 && iters == 20)
    PreNorm<32, 1024, true>
        <<<tokens + (tokens + 7) / 8, 1024, hidden * sizeof(float), stream>>>(
            mul, squares, scale, base,
            static_cast<const __mt_bfloat16*>(residual),
            static_cast<const __mt_bfloat16*>(weight),
            static_cast<__mt_bfloat16*>(out), post, comb, tokens, hidden,
            rms_eps, hc_eps, iters, norm_eps);
  else if (splits == 32)
    PreNorm<32, 1024><<<tokens, 1024, hidden * sizeof(float), stream>>>(
        mul, squares, scale, base, static_cast<const __mt_bfloat16*>(residual),
        static_cast<const __mt_bfloat16*>(weight),
        static_cast<__mt_bfloat16*>(out), post, comb, tokens, hidden, rms_eps,
        hc_eps, iters, norm_eps);
  else if (tokens <= 256)
    PreNorm<16, 1024><<<tokens, 1024, hidden * sizeof(float), stream>>>(
        mul, squares, scale, base, static_cast<const __mt_bfloat16*>(residual),
        static_cast<const __mt_bfloat16*>(weight),
        static_cast<__mt_bfloat16*>(out), post, comb, tokens, hidden, rms_eps,
        hc_eps, iters, norm_eps);
  else
    PreNorm<16, 256><<<tokens, 256, hidden * sizeof(float), stream>>>(
        mul, squares, scale, base, static_cast<const __mt_bfloat16*>(residual),
        static_cast<const __mt_bfloat16*>(weight),
        static_cast<__mt_bfloat16*>(out), post, comb, tokens, hidden, rms_eps,
        hc_eps, iters, norm_eps);
}
}  // namespace infini::ops::mhc_detail
