// Build with INFINIOPS_HYGON_ONLINE_LAYER_NORM_TRAINING=ON on gfx936.
// Use separate processes to check INFINIOPS_ONLINE=0 with --expect-offline
// and INFINIOPS_ONLINE=1 with --expect-online. The latter checks sampler entry.
// Standalone next SDK regression. Compare aligned calls with the same data
// rebound one BF16 past a word boundary, including all FP32 statistic bits.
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
using Bits = std::uint16_t;
constexpr unsigned rows = 1025, width = 1024;
constexpr auto bf = DataType::kBFloat16;

struct Field {
  Words host;
  Buffer storage;
  unsigned start;

  Field(unsigned size, unsigned offset)
      : host(size / 2 + 4, -9.f), storage(host), start(2 + offset) {}

  void put(unsigned i, Bits value) {
    std::memcpy(reinterpret_cast<char *>(host.data()) + 2 * (i + start), &value, 2);
  }

  void *data() { return static_cast<char *>(storage.data.get()) + 2 * start; }

  void unchanged() const {
    require(!std::memcmp(storage.read().data(), host.data(), storage.bytes()), "input changed");
  }
};

struct Batch {
  Field x, w, b, y;
  Buffer mean, inv;
  explicit Batch(unsigned mask)
      : x(rows * width, mask & 1), w(width, (mask >> 1) & 1), b(width, (mask >> 2) & 1),
        y(rows * width, (mask >> 3) & 1), mean(Words(rows + 2, -9.f)), inv(Words(rows + 2, -9.f)) {
    std::mt19937 rng(143);
    for (unsigned j = 0; j < width; ++j) {
      w.put(j, 0x3f00 + rng() % 256);
      b.put(j, 0xbf00 + rng() % 256);
      // Stride-128 groups cancel at distance 64, then retain the unit residual.
      const unsigned g = j % 128;
      x.put(j, g == 0 ? 0x4c80 : g == 64 ? 0xcc80 : g == 32 ? 0x3f80 : 0);
    }
    constexpr Bits special[] = {0, 0x8000, 1, 0x8001, 0x7f80, 0xff80, 0x7fc1, 0xff81};
    // A split-wave merge can keep finite results yet change the NaN payload in rstd.
    constexpr Bits mixed[] = {0, 0x8000, 1, 0x8001, 0x7f7f, 0xff7f, 0x7f80, 0xff80,
                              0x7fc1, 0xffff, 0x7f81, 0x0080, 0x8080, 0x3f80, 0x3f81};
    for (unsigned i = 1; i < rows; ++i) {
      for (unsigned j = 0; j < width; ++j) {
        const auto bits = rng();
        Bits v = (bits & 0x8000) | (0x3b00 + bits % 2048);
        if (i <= 8) v = special[i - 1];
        if (i > 8 && i % 5 == 0 && j == i % width) v = special[i % 8];
        if (i == 15) v = mixed[(i * width + j) % 15];
        x.put(i * width + j, v);
      }
    }
    for (auto *p : {&x, &w, &b}) p->storage.reset(p->host);
    // Buffer uploads on the default stream. Both execution streams are nonblocking.
    checked(cudaStreamSynchronize(nullptr));
  }

  F::Args args(Device dev) {
    return {Tensor(x.data(), {1, rows, width}, bf, dev), Tensor(w.data(), {width}, bf, dev),
            Tensor(b.data(), {width}, bf, dev), Tensor(y.data(), {1, rows, width}, bf, dev),
            Tensor(static_cast<float *>(mean.data.get()) + 1, {1, rows, 1}, DataType::kFloat32, dev),
            Tensor(static_cast<float *>(inv.data.get()) + 1, {1, rows, 1}, DataType::kFloat32, dev)};
  }

  void check(Batch &ref) {
    for (auto *p : {&x, &w, &b}) p->unchanged();
    for (auto *p : {&mean, &inv}) {
      const auto values = p->read();
      require(values.front() == -9.f && values.back() == -9.f, "statistics guard");
      const auto expected = (p == &mean ? ref.mean : ref.inv).read();
      require(!std::memcmp(values.data(), expected.data(), p->bytes()), "statistics bits");
    }
    require(mean.read()[1] == 1.f / 128, "mean residual");
    const auto reference = ref.y.storage.read();
    auto expected = y.host;
    std::memcpy(reinterpret_cast<char *>(expected.data()) + 2 * y.start,
                reinterpret_cast<const char *>(reference.data()) + 2 * ref.y.start, 2 * rows * width);
    require(!std::memcmp(y.storage.read().data(), expected.data(), y.storage.bytes()), "output or guard");
  }
};
} // namespace

int main(int argc, char **argv) {
  require(argc == 1 || (argc == 2 && (!std::strcmp(argv[1], "--expect-online") ||
                                     !std::strcmp(argv[1], "--expect-offline"))), "online test option");
  int count;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "expose one Hygon device");
  checked(cudaSetDevice(0));
  Stream first, second;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = first.handle;
  Batch ref(1);
  auto plan = sdk::global_registry().prepare<F>(ctx, ref.args(ctx.device), {1.e-6});
  require(plan.provider_id() == std::string("hygon.dtk.layer_norm_training:") + F::hash, "provider");
  plan.run(ctx, ref.args(ctx.device));
  checked(cudaStreamSynchronize(first.handle));
  ref.check(ref);
  for (unsigned mask : {0u, 2u, 4u, 8u, 0u}) {
    Batch data(mask);
    ctx.stream = mask ? first.handle : second.handle;
    plan.run(ctx, data.args(ctx.device));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    data.check(ref);
  }
  const auto &registry = sdk::global_registry();
  const Policy paired{std::string("hygon.dtk.layer_norm_training.paired:") + F::hash};
  const auto a = ref.args(ctx.device);
  const F::Attrs attrs{1.e-6};
  auto trial = registry.prepare<F>(ctx, a, attrs, paired);
  require(trial.provider_id() == paired.provider_id && trial.workspace_size_in_bytes() == 0, "paired");
  for (unsigned mask : {0u, 1u, 2u, 4u, 8u, 0u}) {
    Batch data(mask);
    ctx.stream = mask ? first.handle : second.handle;
    trial.run(ctx, data.args(ctx.device));
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    data.check(ref);
  }
  Context missing(ctx.device);
  require(!trial.run_if_supported(missing, a, attrs), "missing stream");
  const F::Args alias{a.input, a.weight, a.bias, a.out, a.mean, a.mean};
  require(!trial.run_if_supported(ctx, alias, attrs), "statistics overlap");
  const F::Args partial{a.input, a.weight, std::nullopt, a.out, a.mean, a.rstd};
  auto preference = registry.resolve_preference<F>(ctx, paired);
  auto fallback = registry.prepare_preferred<F>(ctx, partial, attrs, [&](const auto &) { return &preference; });
  require(fallback.provider_id() == plan.provider_id(), "partial affine fallback");
  if (argc == 2) {
    require(!registry.invoke_online<F>(ctx, a, attrs, paired), "explicit policy entered tuning");
    Batch data(0);
    const auto args = data.args(ctx.device);
    unsigned sampled = 0;
    for (int i = 0; i < 18; ++i) {
      data.y.storage.reset(data.y.host);
      data.mean.reset(Words(rows + 2, -9.f));
      data.inv.reset(Words(rows + 2, -9.f));
      checked(cudaStreamSynchronize(nullptr));
      ctx.stream = i % 2 ? first.handle : second.handle;
      if (registry.invoke_online<F>(ctx, args, attrs, {}))
        ++sampled;
      else
        registry.prepare_fixed<F>(ctx, args, attrs).call(ctx, args);
      checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
      data.check(ref);
    }
    require((sampled != 0) == !std::strcmp(argv[1], "--expect-online"), "online dispatch");
    require(registry.prepare<F>(ctx, a, attrs).provider_id() == plan.provider_id(), "retained plan changed");
    std::cout << "online_dispatches=" << sampled << "\n";
  }
  ref.check(ref);
  std::cout << "PASS " << trial.provider_id() << " default=" << plan.provider_id() << "\n";
  std::cout << "PASS BF16 1025x1024 FP32 statistic bits, guards, alignment and stream rebind\n";
}
