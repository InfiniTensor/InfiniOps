#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <limits>
#include <type_traits>

namespace infini::ops::nvidia::random_fill_detail {
struct Interval {
  float low, high;
};

// Find the first and last representable outputs in [from, to). First round
// inwards in FP32; directed rounding to a nested format preserves that bound.
template<class T>
Interval interval(double from, double to) {
  if (from == to) {
    const float endpoint = static_cast<float>(T(from));
    return {endpoint, endpoint};
  }
  constexpr auto infinity = std::numeric_limits<float>::infinity();
  float low = static_cast<float>(from);
  float high = static_cast<float>(to);
  if (low < from) low = std::nextafter(low, infinity);
  if (high >= to) high = std::nextafter(high, -infinity);
  if constexpr (std::is_same_v<T, __half>) {
    return {float(__float2half_ru(low)), float(__float2half_rd(high))};
  } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return {float(__float2bfloat16_ru(low)), float(__float2bfloat16_rd(high))};
  } else {
    static_assert(std::is_same_v<T, float>);
    return {low, high};
  }
}
} // namespace infini::ops::nvidia::random_fill_detail
