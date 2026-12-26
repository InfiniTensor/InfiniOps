#pragma once

#include "../../../training_backend.h"

namespace infini::ops::metax::gelu_backward {
using BF16 = metax_training::Backend::BFloat16;

// Keep the FP32 operation order of cuda_style/gelu/backward.cuh, including
// its distinction between finite overflow in x*x and non-finite input.
template<bool Approximate>
__device__ float derivative(float x) {
  if constexpr (Approximate) {
    constexpr float c = 0.7978845608028654f;
    constexpr float k = 0.044715f;
    const float x2 = x * x;
    const float t = tanhf(c * (x + k * x * x2));
    if (isfinite(x) && isinf(x2)) return 0.5f * (1.0f + t);
    return 0.5f * (1.0f + t) +
           0.5f * x * (1.0f - t * t) * c * (1.0f + 3.0f * k * x2);
  } else {
    return 0.5f * (1.0f + erff(x * 0.7071067811865475f)) +
           x * expf(-0.5f * x * x) * 0.3989422804014327f;
  }
}

template<int N> struct alignas(N * sizeof(BF16)) Pack {
  BF16 v[N];
};
} // namespace infini::ops::metax::gelu_backward
