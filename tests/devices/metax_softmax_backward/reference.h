#pragma once
#include "../metax_device_fixture.h"
#include <infini/ops/contracts/softmax_backward.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>

namespace softmax_test {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::SoftmaxBackward;

template<class T> float decode(T value) {
  if constexpr (sizeof(T) == 4) return value;
  uint32_t bits = uint32_t(value) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(result));
  return result;
}

template<class T> T encode(float value) {
  if constexpr (sizeof(T) == 4) return value;
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if (std::isnan(value)) return 0x7fc0;
  return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

template<class T> struct Rows {
  static constexpr auto type = sizeof(T) == 4 ? DataType::kFloat32 : DataType::kBFloat16;
  size_t width;
  std::vector<T> grad, saved;
  Rows(size_t n, size_t w, bool special) : width(w), grad(n*w), saved(n*w) {
    std::vector<double> exp_logits(w);
    uint32_t seed = 20261226;
    auto sample = [&] {
      seed = seed * 1664525u + 1013904223u;
      return (int(seed >> 16) - 32768) / 8192.;
    };
    for (size_t r = 0; r < n; ++r) {
      double denom = 0;
      for (size_t j = 0; j < w; ++j) {
        grad[r*w+j] = encode<T>(sample());
        exp_logits[j] = (r % 3 == 0 && j > w/2) ? 0. : std::exp(sample());
        denom += exp_logits[j];
      }
      for (size_t j = 0; j < w; ++j) saved[r*w+j] = encode<T>(exp_logits[j] / denom);
    }
    if (special) {
      require(n >= 8 && w >= 3, "special rows");
      grad[w-1] = encode<T>(INFINITY); // masked 0 * inf
      grad[w] = encode<T>(INFINITY);
      grad[3*w-1] = encode<T>(-INFINITY);
      saved[3*w] = encode<T>(NAN);
      grad[4*w+1] = encode<T>(NAN);
      saved[6*w-1] = encode<T>(INFINITY);
      std::fill_n(saved.begin()+6*w, w, T{});
      saved[8*w-1] = encode<T>(1.f);
      std::fill_n(saved.begin()+7*w, w-1, T{});
    }
  }
  void verify(const T *out) const {
    double maximum = 0;
    size_t invalid = 0, nonfinite = 0;
    for (size_t begin = 0; begin < grad.size(); begin += width) {
      double dot = 0;
      for (size_t i = begin; i < begin+width; ++i)
        dot += double(decode(grad[i])) * decode(saved[i]);
      for (size_t i = begin; i < begin+width; ++i) {
        double expected = decode(saved[i]) * (decode(grad[i]) - dot);
        double value = decode(out[i]);
        bool ok = std::isnan(expected) ? std::isnan(value) : value == expected;
        if (std::isfinite(expected)) {
          double err = std::abs(value-expected);
          maximum = std::max(maximum, err);
          // One BF16 rounding plus FP32 dot and subtraction error.
          ok = err <= (sizeof(T)==2 ? 0.00391 : 2e-6)*std::abs(expected)
                     + 3e-6*std::abs(decode(saved[i]));
        } else ++nonfinite;
        if (!ok && ++invalid < 4)
          std::cerr << "index " << i << " expected " << expected << " got " << value << std::endl;
      }
    }
    std::cout << " fp64_max_abs=" << maximum << " nonfinite=" << nonfinite
              << " mismatches=" << invalid << std::endl;
    require(!invalid, "FP64 reference");
  }
};
} // namespace softmax_test
