#include "../ascend_common/device_fixture.h"
#include <infini/ops/contracts/rms_norm_with_stats.h>

#include <cmath>
#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using B = infini::rt::BFloat16;
const Policy rows_policy{"ascend_vector.ascend.normalization.rms_norm_with_stats.rows"};

float round_bf16(float x) {
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
  std::memcpy(&x, &bits, sizeof(bits));
  return x;
}

void run(Device device, rt::Stream stream, size_t rows, size_t width) {
  constexpr float eps = 1.e-6f;
  constexpr auto bf = DataType::kBFloat16;
  const size_t n = rows * width;
  std::vector<B> input(n), weight(width);
  for (size_t i = 0; i < n; ++i)
    input[i] = B::FromFloat(i < width ? 0.f : (int(i * 13 % 521) - 260) / 93.f);
  for (size_t j = 0; j < width; ++j)
    weight[j] = B::FromFloat((int(j * 7 % 41) - 20) / 17.f);

  Context ctx(device);
  ctx.stream = stream;
  Buffer<B> xb(stream, input), wb(stream, weight);
  const auto x = xb.view(device, {rows, width}, bf), w = wb.view(device, {width}, bf);
  for (int mode : {0, 1}) {
    Buffer<B> yb(stream, std::vector<B>(n + 16, B::FromFloat(-37.f)));
    Buffer<float> rb(stream, std::vector<float>(rows + 8, -37.f));
    const auto y = yb.view(device, {rows, width}, bf);
    const auto r = rb.view(device, {rows}, DataType::kFloat32);
    using functional::can_prepare_rms_norm_with_stats;
    // A native-only SDK must not acquire a default. In a mixed SDK the
    // default, when supported, must remain the existing provider.
    if (can_prepare_rms_norm_with_stats(ctx, {x, w, y, r}, {eps, mode})) {
      auto selected = functional::prepare_rms_norm_with_stats(ctx, x, w, y, r, {eps, mode});
      require(selected.provider_id() != rows_policy.provider_id, "statistics variant became default");
    }
    require(!can_prepare_rms_norm_with_stats(ctx, {x, w, x, r}, {eps, mode}, rows_policy) &&
            !can_prepare_rms_norm_with_stats(ctx, {x, w, y, r}, {0.f, mode}, rows_policy) &&
            !can_prepare_rms_norm_with_stats(ctx, {x, w, y, r}, {eps, 2}, rows_policy),
            "invalid RMSNorm statistics accepted");
    auto plan = functional::prepare_rms_norm_with_stats(ctx, x, w, y, r, {eps, mode}, rows_policy);
    require(plan.provider_id() == rows_policy.provider_id,
            "unexpected RMSNorm statistics route");
    plan.call(ctx, {x, w, y, r});
    const auto values = yb.read();
    const auto stats = rb.read();
    for (size_t i = 0; i < rows; ++i) {
      double ss = 0;
      for (size_t j = 0; j < width; ++j) {
        double a = input[i * width + j].ToFloat();
        ss += a * a;
      }
      double inv = 1. / std::sqrt(ss / width + eps);
      require(std::abs(stats[i] - inv) <= 2.e-6 * inv + 1.e-6, "inverse RMS mismatch");
      for (size_t j = 0; j < width; ++j) {
        float u = input[i * width + j].ToFloat() * stats[i], g = weight[j].ToFloat();
        float expected = round_bf16(mode ? u * (1.f + g) : round_bf16(u) * g);
        require(values[i * width + j].ToFloat() == expected, "affine rounding mismatch");
      }
    }
    for (size_t j = n; j < values.size(); ++j)
      require(values[j].ToFloat() == -37.f, "output guard");
    for (size_t j = rows; j < stats.size(); ++j)
      require(stats[j] == -37.f, "statistics guard");
  }
  std::cout << "PASS stats " << rows << ' ' << width << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "pass device index");
    auto device = select_device(std::stoi(argv[1]));
    Stream stream;
    run(device, stream.value, 316, 2048);
    run(device, stream.value, 330, 3584);
    run(device, stream.value, 683, 4096);
    run(device, stream.value, 716, 3584);
    for (size_t width : {1, 4, 511, 512, 4095, 4097, 8193})
      run(device, stream.value, 5, width);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
