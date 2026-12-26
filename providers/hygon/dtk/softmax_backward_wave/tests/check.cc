#include <infini/ops/contracts/softmax_backward.h>
#include "tests/devices/cuda_eager_fixture.h"

#include <infini/rt.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::SoftmaxBackward;
constexpr size_t width = 4096, rows = 9, n = rows * width;
const Policy wave{std::string("hygon.dtk.softmax_backward_wave:") + Op::hash};
const auto native = std::string("hygon.dtk.softmax_backward:") + Op::hash;

void check(const char *online) {
  Device device(Device::Type::kHygon, 0);
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.handle;
  const auto &reg = sdk::global_registry();
  std::vector<float> g(n + 16, -9), y(g), sentinel(g);
  for (size_t i = 0; i < n + 16; ++i) {
    g[i] = (int((i * 2654435761u) % 65537) - 32768) * 0x1p-14f;
    y[i] = 0x1p-12f;
  }
  for (size_t r : {0u, 1u}) {
    const size_t start = r * width;
    for (size_t i = start; i < start + width; ++i) g[i] = y[i] = 0;
    for (auto j : {0, 1, 256, 512}) y[start + j] = .25f;
    g[start] = 8.f;
    g[start + 256] = r ? -8.f : 0x1p-22f;
    g[start + 512] = r ? 0x1p-22f : -8.f;
  }
  y[2 * width] = 0;
  g[2 * width] = INFINITY;
  y[4 * width - 1] = NAN;
  Buffer grad(g), saved(y), result(sentinel);
  auto view = [&](Buffer &b, size_t off) {
    return Tensor(static_cast<float *>(b.data.get()) + off, {rows, width}, DataType::kFloat32, device);
  };
  auto bind = [&](size_t off) {
    return Op::Args{view(grad, off), view(saved, off), view(result, off)};
  };
  auto a = bind(0);
  auto plan = reg.prepare<Op>(ctx, a, {-1}, wave);
  require(reg.prepare<Op>(ctx, a, {-1}).provider_id() == native, "default changed");
  require(plan.provider_id() == wave.provider_id && !plan.capture_safe() &&
          !plan.workspace_size_in_bytes(), "wave metadata");
  const auto pref = reg.resolve_preference<Op>(ctx, wave);
  auto select = [&](const auto &) { return &pref; };
  auto retained = reg.prepare_preferred<Op>(ctx, a, {1}, select);
  require(retained.provider_id() == native, "retained plan narrowed bindings");
  auto immediate = reg.try_prepare_preferred<Op>(ctx, a, {1}, select, true);
  require(immediate && immediate->provider_id() == wave.provider_id, "positive axis");
  require(!reg.can_replace<Op>(ctx, a, {-1}, wave), "retained replacement");
  checked(cudaStreamSynchronize(nullptr));
  require(retained.run_if_supported(ctx, bind(1), {1}), "unaligned default rebind");
  checked(cudaStreamSynchronize(first.handle));
  result.reset(sentinel);
  checked(cudaStreamSynchronize(nullptr));
  require(reg.prepare_preferred<Op>(ctx, bind(1), {-1}, select).provider_id() == native,
          "unaligned preference fallback");
  require(!plan.run_if_supported(Context(device), a, {-1}), "null stream");
  require(!plan.run_if_supported(ctx, bind(1), {-1}), "misaligned rebind");
  require(!plan.run_if_supported(ctx, {a.grad_output, a.output, view(grad, 4)}, {-1}), "overlap");
  require(!plan.run_if_supported(ctx, {a.grad_output, a.output, a.output}, {-1}), "alias");
  Tensor padded(grad.data.get(), {rows, width}, DataType::kFloat32, device, {width + 1, 1});
  require(!reg.can_prepare<Op>(ctx, {padded, a.output, a.grad_input}, {-1}, wave), "padded");
  require(!reg.can_prepare<Op>(ctx, a, {0}, wave), "axis");
  unsigned requests = 0, sampled = 0, reused = 0;
  auto replay = [&](const Op::Args &args, cudaStream_t stream, size_t off,
                    const float *dy, const float *prob, bool immediate = false) {
    ctx.stream = stream;
    result.reset(sentinel);
    checked(cudaStreamSynchronize(nullptr));
    if (!immediate) {
      plan.run(ctx, args);
    } else if (++requests <= 4) {
      functional::softmax_backward_args(ctx, args, {-1});
    } else if (reg.invoke_online<Op>(ctx, args, {-1}, {})) {
      // One eligible challenger on a synchronized stream. The first nine
      // dispatches are warmup and two timing rounds, not winner reuse.
      if (requests <= 13) ++sampled;
      else ++reused;
    } else {
      reg.prepare_fixed<Op>(ctx, args, {-1}, {}).call(ctx, args);
    }
    checked(cudaStreamSynchronize(stream));
    const auto actual = result.read();
    auto expected = sentinel;
    for (size_t start = 0; start < n; start += width) {
      float sums[256] = {};
      for (size_t j = 0; j < width; ++j)
        sums[j % 256] = std::fma(dy[start + j], prob[start + j], sums[j % 256]);
      for (size_t step = 128; step; step /= 2)
        for (size_t j = 0; j < step; ++j) sums[j] += sums[j + step];
      for (size_t i = start; i < start + width; ++i)
        expected[off + i] = prob[i] * (dy[i] - sums[0]);
    }
    for (size_t i = 0; i < actual.size(); ++i)
      require(std::isnan(expected[i]) ? std::isnan(actual[i]) :
                  !std::memcmp(&expected[i], &actual[i], sizeof(float)), "gradient or guard");
    require(!std::memcmp(grad.read().data(), g.data(), grad.bytes()), "gradient changed");
    require(!std::memcmp(saved.read().data(), y.data(), saved.bytes()), "probabilities changed");
  };
  replay(bind(0), first.handle, 0, g.data(), y.data());
  replay(bind(4), second.handle, 4, g.data() + 4, y.data() + 4);
  // Read-only views may coincide or overlap. Use the same strict plan.
  for (size_t shift : {0u, 4u})
    replay({view(saved, shift), a.output, a.grad_input}, first.handle, 0,
           y.data() + shift, y.data());
  if (online) {
    require(!reg.invoke_online<Op>(ctx, a, {-1}, wave), "explicit policy entered tuning");
    require(reg.can_replace<Op>(ctx, a, {-1}, wave, true), "aligned eligibility");
    require(!reg.can_replace<Op>(ctx, bind(1), {-1}, wave, true), "misaligned eligibility");
    require(!reg.invoke_online<Op>(ctx, {a.output, a.output, a.grad_input}, {-1}, {}),
            "duplicate input addresses entered tuning");
    for (int i = 0; i < 18; ++i)
      replay(a, i % 2 ? first.handle : second.handle, 0, g.data(), y.data(), true);
    const bool enabled = std::string(online) == "--expect-online";
    require(sampled == (enabled ? 9u : 0u), "online dispatch");
    require(!reused || (enabled && reused == 5), "inconsistent winner reuse");
    require(reg.prepare_for<Op>(ctx, a, {-1}, sdk::Use::Cached).provider_id() == native,
            "cached plan changed");
    require(reg.prepare<Op>(ctx, a, {-1}).provider_id() == native, "retained plan changed");
    std::cout << "online_dispatches=" << sampled + reused
              << " sampled=" << sampled << " reused=" << reused << "\n";
  }
  std::cout << "PASS " << plan.provider_id() << " FP32 order, alias, fallback and rebind\n";
}
} // namespace

int main(int argc, char **argv) {
  require(argc == 1 || (argc == 2 && (!std::strcmp(argv[1], "--expect-online") ||
                                     !std::strcmp(argv[1], "--expect-offline"))), "online test option");
  infini::rt::set_runtime_device_type(Device::Type::kHygon);
  checked(cudaSetDevice(0));
  check(argc > 1 ? argv[1] : nullptr);
}
