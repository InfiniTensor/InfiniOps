// Compare with the same FP32 DIRECT convolution followed by a host FP32 add.
// Separate output buffers make the comparison independent of stale bindings.
#include "device.h"
#include <infini/ops/contracts/conv2d.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Contract = contracts::Conv2d;
using Values = std::vector<float>;
constexpr auto fp32 = DataType::kFloat32;
constexpr std::size_t guard = 64;
constexpr float poison = -777.f;

void exercise(Device device, std::size_t batch, std::size_t channels,
              std::size_t width, std::size_t filters, std::size_t kernel, int padding) {
  const auto side = width + 2 * padding - kernel + 1;
  const auto count = batch * filters * side * side;
  Values x(batch * channels * width * width);
  Values w(filters * channels * kernel * kernel);
  Values bias(2 * filters + 2 * guard, poison), initial(count + 2 * guard, poison);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = (int((i * 37 + 1) % 227) - 113) / 107.f;
  for (std::size_t i = 0; i < w.size(); ++i)
    w[i] = (int((i * 17 + 3) % 101) - 50) / 139.f;
  Buffer input(x.size() * sizeof(float)), weight(w.size() * sizeof(float));
  Buffer a(bias.size() * sizeof(float)), b(a.bytes);
  Buffer plain(initial.size() * sizeof(float)), first(plain.bytes), second(plain.bytes);
  input.put(x);
  weight.put(w);
  plain.put(initial);
  first.put(initial);
  second.put(initial);

  auto vector = [&](Buffer &v) {
    return Tensor(static_cast<float *>(v.data) + guard, {filters}, fp32, device);
  };
  auto args = [&](Buffer &out, std::optional<Tensor> value) -> Contract::Args {
    return {Tensor(input.data, {batch, channels, width, width}, fp32, device),
            Tensor(weight.data, {filters, channels, kernel, kernel}, fp32, device),
            value, Tensor(static_cast<float *>(out.data) + guard,
                          {batch, filters, side, side}, fp32, device)};
  };
  Queue q1, q2;
  Context ctx(device);
  ctx.stream = q1.value;
  const auto &registry = sdk::global_registry();
  const Contract::Attrs attrs{{1, 1}, {padding, padding}, {1, 1}, 1};
  auto base = registry.prepare<Contract>(ctx, args(plain, std::nullopt), attrs);
  auto plan = registry.prepare<Contract>(ctx, args(first, vector(a)), attrs);
  require(plan.provider_id() == std::string("cambricon.cnnl.conv2d:") + Contract::hash &&
          plan.provider_id() == base.provider_id(), "expected CNNL Conv2d");
  const Tensor strided(static_cast<float *>(a.data) + guard, {filters}, fp32, device, {2});
  require(!registry.can_prepare<Contract>(ctx, args(first, strided), attrs), "accepted strided bias");
  require(!registry.can_prepare<Contract>(ctx, args(first, vector(first)), attrs), "accepted output alias");
  Buffer scratch(std::max(base.workspace_size_in_bytes(), plan.workspace_size_in_bytes()));
  ctx.workspace = scratch.data;
  ctx.workspace_size_in_bytes = scratch.bytes;
  base.run(ctx, args(plain, std::nullopt));
  check(cnrtQueueSync(q1.value));
  const auto reference = plain.get<float>();
  Values saved;
  for (int pass = 0; pass < 2; ++pass) {
    auto &live_bias = pass ? b : a;
    auto &live_output = pass ? second : first;
    for (std::size_t c = 0; c < filters; ++c)
      bias[guard + c] = float(c + 1) / (pass ? -13.f : 17.f);
    live_bias.put(bias);
    ctx.stream = pass ? q2.value : q1.value;
    auto live = args(live_output, vector(live_bias));
    require(!plan.run_if_supported(ctx, args(live_output, std::nullopt), attrs), "bias presence changed");
    plan.run(ctx, live);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    auto expected = initial;
    for (std::size_t i = 0; i < count; ++i) {
      require(std::isfinite(reference[guard + i]), "nonfinite convolution");
      expected[guard + i] = reference[guard + i] + bias[guard + i / (side * side) % filters];
    }
    auto result = live_output.get<float>();
    require(std::memcmp(result.data(), expected.data(), first.bytes) == 0, "FP32 bias, guard or order");
    require(live_bias.get<float>() == bias, "modified bias");
    if (pass)
      require(first.get<float>() == saved, "modified stale output");
    else
      saved = result;
  }
  require(input.get<float>() == x && weight.get<float>() == w, "modified operand");
  std::cout << batch << " x " << channels << " -> " << filters << " k=" << kernel
            << " side=" << side << " checked=" << 2 * count << " workspace=" << scratch.bytes << '\n';
}
} // namespace

int main() try {
  using namespace infini::ops;
  cambricon_test::use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  const Device device(Device::Type::kCambricon, 0);
  exercise(device, 2, 3, 9, 7, 3, 1);
  exercise(device, 32, 3, 32, 6, 5, 0);
  exercise(device, 32, 6, 14, 16, 5, 0);
  exercise(device, 32, 3, 32, 64, 3, 1);
  exercise(device, 32, 64, 16, 128, 3, 1);
  exercise(device, 32, 128, 8, 256, 3, 1);
  exercise(device, 32, 256, 8, 256, 3, 1);
  exercise(device, 32, 256, 4, 512, 3, 1);
  exercise(device, 32, 512, 4, 512, 3, 1);
  exercise(device, 32, 512, 2, 512, 3, 1);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
