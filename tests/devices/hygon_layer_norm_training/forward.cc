// Standalone regression against an installed Hygon LayerNorm training SDK.
#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/layer_norm_training.h>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using F = contracts::LayerNormTraining;
using Words = std::vector<float>;
constexpr unsigned rows = 4096, width = 1152;
constexpr auto bf = DataType::kBFloat16;

void put(Words &words, unsigned index, float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const auto high = static_cast<std::uint16_t>(bits >> 16);
  std::memcpy(reinterpret_cast<char *>(words.data()) + 2 * index, &high, sizeof(high));
}

void *offset(Buffer &buffer, unsigned elements) {
  return static_cast<char *>(buffer.data.get()) + 2 * elements;
}

struct Case {
  unsigned start;
  Buffer x, weight, bias, y, mean, inv;
  Words expected, means, inverse;

  Case(unsigned start, int shift)
      : start(start), x(Words(rows * width / 2 + 4)), weight(Words(width / 2 + 4)),
        bias(Words(width / 2 + 4)), y(Words(rows * width / 2 + 4, -9.f)),
        mean(Words(rows + 2, -9.f)), inv(Words(rows + 2, -9.f)),
        expected(y.read()), means(mean.read()), inverse(inv.read()) {
    auto input = x.read(), w = weight.read(), b = bias.read();
    for (unsigned j = 0; j < width; ++j) {
      put(w, start + j, shift + (j % 3) * 0.5f);
      put(b, start + j, shift * 0.25f);
    }
    for (unsigned i = 0; i < rows; ++i) {
      const float center = shift + (i % 5) * 0.25f;
      const float radius = i % 2 ? 0.5f : 2.f;
      means[i + 1] = center;
      inverse[i + 1] = 1.f / radius;
      for (unsigned j = 0; j < width; ++j) {
        const float sign = (i + j) % 2 ? -1.f : 1.f;
        const auto k = start + i * width + j;
        put(input, k, center + sign * radius);
        put(expected, k, sign * (shift + (j % 3) * 0.5f) + shift * 0.25f);
      }
    }
    x.reset(input);
    weight.reset(w);
    bias.reset(b);
    checked(cudaStreamSynchronize(nullptr));
  }

  F::Args args(Device device) {
    return {Tensor(offset(x, start), {1, rows, width}, bf, device),
            Tensor(offset(weight, start), {width}, bf, device),
            Tensor(offset(bias, start), {width}, bf, device),
            Tensor(offset(y, start), {1, rows, width}, bf, device),
            Tensor(offset(mean, 2), {1, rows, 1}, DataType::kFloat32, device),
            Tensor(offset(inv, 2), {1, rows, 1}, DataType::kFloat32, device)};
  }

  void check() {
    const auto out = y.read();
    require(!std::memcmp(out.data(), expected.data(), y.bytes()), "output or guard changed");
    require(mean.read() == means && inv.read() == inverse, "statistics or guard changed");
  }
};

// The 128 strided groups are constant. The first merge cancels +2^26
// against -2^26 before it sees the unit residual at distance 32.
void check_order(Context &ctx, Case &data) {
  auto x = data.x.read(), w = data.weight.read(), b = data.bias.read();
  for (unsigned j = 0; j < width; ++j) {
    const unsigned group = j % 128;
    put(x, data.start + j, group == 0 ? 0x1p26f : group == 64 ? -0x1p26f : group == 32 ? 1.f : 0.f);
  }
  // A finite row with an affine product just below a BF16 rounding tie.
  // Separately rounded FP32 multiplication lands on the tie (0x3be4
  // after round-to-even), while a fused multiply-add gives 0x3be3.
  std::mt19937 rng(24);
  rng.discard(18 * width);
  for (unsigned j = 0; j < width; ++j)
    put(x, data.start + width + j, (int(rng() % 32767) - 16383) / 8192.f);
  put(w, data.start + 502, -0x1.b4p+0f);
  put(b, data.start + 502, 0x1.c6p+0f);
  data.x.reset(x);
  data.weight.reset(w);
  data.bias.reset(b);
  checked(cudaStreamSynchronize(nullptr));
  auto args = data.args(ctx.device);
  auto plan = sdk::global_registry().prepare<F>(ctx, args, {1.e-6});
  plan.run(ctx, args);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  require(data.mean.read()[1] == 1.f / 128, "lost mean residual");
  const auto out = data.y.read();
  std::uint16_t bits;
  std::memcpy(&bits, reinterpret_cast<const char *>(out.data()) + 2 * (data.start + width + 502), 2);
  require(bits == 0x3be4, "affine rounding");
}
} // namespace

int main() {
  int devices;
  checked(cudaGetDeviceCount(&devices));
  require(devices == 1, "expose one Hygon device");
  checked(cudaSetDevice(0));
  Stream stream;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = stream.handle;
  Case first(2, 1), shifted(1, -1), last(2, 2);
  auto plan = sdk::global_registry().prepare<F>(ctx, first.args(ctx.device), {0.});
  require(plan.provider_id() == std::string("hygon.dtk.layer_norm_training:") + F::hash, "provider");
  for (auto *data : {&first, &shifted, &last})
    plan.run(ctx, data->args(ctx.device));
  checked(cudaStreamSynchronize(stream.handle));
  for (auto *data : {&first, &shifted, &last})
    data->check();
  check_order(ctx, first);
  std::cout << "PASS BF16 4096x1152 aligned/shifted/aligned rebind\n";
}
