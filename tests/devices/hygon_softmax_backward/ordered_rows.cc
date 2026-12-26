#include <infini/ops/contracts/softmax_backward.h>
#include "../cuda_eager_fixture.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Backward = contracts::SoftmaxBackward;

// The original DTK kernel owns 256 independent FP32 dot products per row.
// In particular, cancelling columns 0 and 256 must precede adding column 512.
float ordered_dot(const float *g, const float *y, std::size_t width) {
  float sums[256] = {};
  for (std::size_t i = 0; i < width; ++i)
    sums[i % 256] = std::fma(g[i], y[i], sums[i % 256]);
  for (unsigned stride = 128; stride; stride /= 2)
    for (unsigned i = 0; i < stride; ++i)
      sums[i] += sums[i + stride];
  return sums[0];
}

void check(std::size_t width) {
  constexpr std::size_t rows = 13;
  constexpr float guard = -87.f;
  const auto pitch = rows * width + 8;
  std::vector<float> g(2 * pitch, guard), y(g), expected(g);
  std::mt19937 gen(143);
  for (auto off : {std::size_t(0), pitch + 1}) {
    for (std::size_t r = 0; r < rows; ++r) {
      const auto base = off + r * width;
      for (std::size_t j = 0; j < width; ++j) {
        float &v = g[base + j], &p = y[base + j];
        v = (int(gen() % 16777216) - 8388608) * 0x1p-22f;
        p = j % 7 ? (gen() % 16777216) * 0x1p-23f / width : 0.f;
        if (r == 1) p = 0.f;
        if (r == 2) p = j + 1 == width ? 1.f : 0.f;
        if (r == 3 && j == 0) v = INFINITY; // 0 * Inf contributes NaN.
        if (r == 4 && j + 1 == width) p = NAN;
        if (r == 5 && j + 1 == width) v = -INFINITY;
        if (r == 6) {
          v = j == 0 ? 8.f : j == 256 ? -8.f : j == 512 ? 0x1p-21f : 0.f;
          p = j == 0 || j == 1 || j == 256 || j == 512 ? .25f : 0.f;
        }
        if (r == 7) v = j % 2 ? -0.f : 0.f;
        if (r == 8 && j == 1) v = 0x1p-140f;
        if (r == 9 && j == width / 2) v = NAN;
        if (r == 10) {
          // The 128 merge precedes the 64 merge, then the 32 merge.
          v = j == 0 ? 8.f : j == 128 ? -8.f : j == 64 ? 0x1p-21f : 0.f;
          p = j == 0 || j == 1 || j == 128 || j == 64 ? .25f : 0.f;
        }
      }
      const float dot = ordered_dot(g.data() + base, y.data() + base, width);
      for (auto i = base; i < base + width; ++i)
        expected[i] = y[i] * (g[i] - dot);
      if (r == 6 || r == 10) require(expected[base + 1] == -0x1p-25f, "cancellation");
    }
  }

  Buffer grad(g), saved(y), out(std::vector<float>(expected.size(), guard));
  const Device d(Device::Type::kHygon, 0);
  auto view = [&](Buffer &b, std::size_t off) {
    return Tensor(static_cast<float *>(b.data.get()) + off, {rows, width}, DataType::kFloat32, d);
  };
  Stream first, second;
  Context ctx(d);
  ctx.stream = first.handle;
  const auto &registry = sdk::global_registry();
  Backward::Args a{view(grad, 0), view(saved, 0), view(out, 0)};
  auto plan = registry.prepare<Backward>(ctx, a, {-1});
  require(plan.provider_id() == std::string("hygon.dtk.softmax_backward:") + Backward::hash,
          "unexpected provider");
  require(!plan.run_if_supported(ctx, {a.grad_output, a.output, view(grad, 1)}, {-1}),
          "overlapping gradient");
  require(!plan.run_if_supported(ctx, {a.grad_output, a.output, a.output}, {-1}),
          "overlapping probabilities");
  // Nonblocking plan streams do not inherit default-stream uploads or fills.
  checked(cudaStreamSynchronize(nullptr));
  plan.run(ctx, a);
  checked(cudaStreamSynchronize(first.handle));
  ctx.stream = second.handle;
  const auto off = pitch + 1;
  plan.run(ctx, {view(grad, off), view(saved, off), view(out, off)});
  checked(cudaStreamSynchronize(second.handle));
  const auto actual = out.read();
  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (std::isnan(expected[i])) require(std::isnan(actual[i]), "NaN propagation");
    else if (std::memcmp(&actual[i], &expected[i], sizeof(float))) {
      std::cerr << "width " << width << " index " << i << " got " << std::hexfloat
                << actual[i] << " expected " << expected[i] << '\n';
      throw std::runtime_error("ordered result or guard mismatch");
    }
  }
  require(!std::memcmp(grad.read().data(), g.data(), grad.bytes()), "modified gradient");
  require(!std::memcmp(saved.read().data(), y.data(), saved.bytes()), "modified probabilities");
}
} // namespace

int main() {
  checked(cudaSetDevice(0));
  for (unsigned boundary = 1280; boundary <= 4352; boundary += 256)
    for (unsigned width : {boundary - 1, boundary, boundary + 1}) check(width);
  std::cout << "Hygon ordered SoftmaxBackward passed\n";
}
