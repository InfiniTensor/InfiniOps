#ifndef INFINI_OPS_ILUVATAR_COMMON_FP8_UTILS_CUH_
#define INFINI_OPS_ILUVATAR_COMMON_FP8_UTILS_CUH_

#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace infini::ops {
namespace fp8_utils {

// Software E4M3 (OCP FP8): 1 sign, 4 exponent (bias 7), 3 mantissa. Max 448,
// subnormal step 2^-9, exponent 15/mantissa 7 is NaN. Round-to-nearest-even.
__device__ __forceinline__ std::uint8_t fp8_e4m3_encode(float x) {
    if (x != x) {
        return 0x7Fu;
    }
    const std::uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
    const float ax = fabsf(x);
    if (ax > 448.0f) {
        // Callers clamp to +-448; treat any excess as NaN (vendor behaviour).
        return 0x7Fu;
    }
    if (ax < 0x1.0p-6f) {
        // Subnormal: value = mantissa * 2^-9. Promote a rounded mantissa of 8
        // to the smallest normal (exponent 1, mantissa 0).
        float mant = rintf(ax * 512.0f);
        if (mant >= 8.0f) {
            return static_cast<std::uint8_t>(sign | 0x08u);
        }
        return static_cast<std::uint8_t>(sign | static_cast<std::uint8_t>(mant));
    }
    int exponent = 0;
    const float mantissa = frexpf(ax, &exponent) * 2.0f;  // [1, 2)
    const int biased = exponent - 1 + 7;
    float mant = (mantissa - 1.0f) * 8.0f;
    float rounded = rintf(mant);
    int e = biased;
    if (rounded >= 8.0f) {
        rounded = 0.0f;
        e += 1;
    }
    if (e > 15) {
        return 0x7Fu;
    }
    return static_cast<std::uint8_t>(sign | (e << 3) |
                                    static_cast<std::uint8_t>(rounded));
}

__device__ __forceinline__ float fp8_e4m3_decode(std::uint8_t v) {
    const float sign = (v & 0x80u) ? -1.0f : 1.0f;
    const int e = (v >> 3) & 0xF;
    const int m = v & 0x7;
    if (e == 15 && m == 7) {
        return __int_as_float(0x7fc00000);  // NaN
    }
    if (e == 0) {
        return sign * ldexpf(static_cast<float>(m), -9);
    }
    return sign * ldexpf(1.0f + static_cast<float>(m) / 8.0f, e - 7);
}

}  // namespace fp8_utils
}  // namespace infini::ops

#endif
