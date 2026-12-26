#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace qkv_test {
using Word = std::uint16_t;
constexpr int K = 1152, N = 3456, max_rows = 769;

// All test values are finite normal numbers or zero.
inline Word rn(float x) {
  std::uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return Word((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float widen(Word x) {
  const std::uint32_t u = std::uint32_t(x) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// Independent integer oracle. Each operand is an integer in [-15,15]
// scaled by 1/32. All partial sums, in units of 1/1024, fit in 19 bits,
// so any FP32 reduction order is exact, including cancellation and ties.
struct Fixture {
  std::vector<Word> x, w, bias, fused, staged;
  Fixture() {
    std::uint32_t state = 20261226;
    auto fill = [&](int count, std::vector<Word> &data) {
      std::vector<int> values(count);
      for (auto &v : values) {
        state = state * 1664525u + 1013904223u;
        v = int((state >> 16) % 31) - 15;
        data.push_back(rn(v / 32.f));
      }
      return values;
    };
    const auto lhs = fill(max_rows * K, x), rhs = fill(N * K, w), b = fill(N, bias);
    fused.resize(max_rows * N);
    staged.resize(max_rows * N);
    for (int i = 0; i < max_rows; ++i)
      for (int j = 0; j < N; ++j) {
        int sum = 0;
        for (int t = 0; t < K; ++t)
          sum += lhs[i * K + t] * rhs[j * K + t];
        fused[i * N + j] = rn((sum + b[j] * 32) / 1024.f);
        staged[i * N + j] = rn(widen(rn(sum / 1024.f)) + b[j] / 32.f);
      }
  }
};
} // namespace qkv_test
