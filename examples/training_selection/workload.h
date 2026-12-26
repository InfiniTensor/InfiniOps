#pragma once
#include <infini/ops/contracts/residual_rms_norm.h>
#include <infini/ops/contracts/residual_rms_norm_backward.h>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace training {
using namespace infini::ops;
using F = contracts::ResidualRmsNorm;
using B = contracts::ResidualRmsNormBackward;
using BF = infini::rt::BFloat16;
using Array = std::vector<BF>;
inline const Device cpu(Device::Type::kCpu, 0);
inline const Context ctx(cpu);

inline void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}

struct Batch {
  size_t rows, width;
  Array x, skip, w, dy, sum, y, dx, dskip;
  std::vector<float> r;

  Batch(size_t n, size_t h, int seed)
      : rows(n), width(h), x(n * h), skip(n * h), w(h), dy(n * h), sum(n * h), y(n * h),
        dx(n * h), dskip(n * h), r(n) {
    auto init = [&](Array &v, int p) {
      for (size_t i = 0; i < v.size(); ++i)
        v[i] = BF::FromFloat((int((i * p + seed) % 257) - 100) / 68.0f);
    };
    init(x, 3);
    init(skip, 7);
    init(w, 13);
    init(dy, 29);
  }

  Tensor matrix(Array &a) { return Tensor(a.data(), {rows, width}, DataType::kBFloat16, cpu); }
  Tensor weight() { return Tensor(w.data(), {width}, DataType::kBFloat16, cpu); }
  Tensor scale() { return Tensor(r.data(), {rows}, DataType::kFloat32, cpu); }
  F::Args forward() {
    return {matrix(x), matrix(skip), weight(), matrix(sum), matrix(y), scale()};
  }
  B::Args backward() {
    return {matrix(dy), std::nullopt, matrix(sum), weight(), scale(), matrix(dx), matrix(dskip),
            std::nullopt};
  }

  // Independent elementwise oracle. No provider is used to seed the backward replay.
  void reference(float eps = 1e-6f) {
    for (size_t row = 0; row < rows; ++row) {
      const size_t offset = row * width;
      float squares = 0;
      for (size_t i = offset; i < offset + width; ++i) {
        sum[i] = BF::FromFloat(x[i].ToFloat() + skip[i].ToFloat());
        squares += sum[i].ToFloat() * sum[i].ToFloat();
      }
      r[row] = 1.0f / std::sqrt(squares / width + eps);
      float dot = 0;
      for (size_t i = offset; i < offset + width; ++i) {
        const float u = sum[i].ToFloat() * r[row];
        const float weight = w[i - offset].ToFloat();
        y[i] = BF::FromFloat(BF::FromFloat(u).ToFloat() * weight);
        dot += BF::FromFloat(dy[i].ToFloat() * weight).ToFloat() * u;
      }
      for (size_t i = offset; i < offset + width; ++i) {
        const float p = BF::FromFloat(dy[i].ToFloat() * w[i - offset].ToFloat()).ToFloat();
        const float u = sum[i].ToFloat() * r[row];
        dx[i] = dskip[i] = BF::FromFloat(r[row] * (p - u * (dot / width)));
      }
    }
  }

  void check(const Batch &ref, bool grad) const {
    require(r == ref.r, "FP32 inverse RMS mismatch");
    for (size_t i = 0; i < sum.size(); ++i) {
      require(sum[i].bits == ref.sum[i].bits && y[i].bits == ref.y[i].bits,
              "BF16 forward mismatch");
      if (grad) require(dx[i].bits == ref.dx[i].bits && dskip[i].bits == ref.dskip[i].bits,
                        "BF16 backward mismatch");
    }
  }
};
} // namespace training
