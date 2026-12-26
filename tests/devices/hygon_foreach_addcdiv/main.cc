#include <infini/ops/contracts/foreach_addcdiv_scalar.h>
#include "../cuda_eager_fixture.h"

#include <cmath>
#include <cstring>
#include <iostream>
#include <strings.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::ForeachAddcdivScalar;

void compare(const Buffer &storage, const std::vector<float> &want, bool output = false) {
  const auto got = storage.read();
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (output && std::isnan(want[i]) && std::isnan(got[i])) continue;
    if (std::memcmp(&got[i], &want[i], sizeof(float))) {
      std::cerr << "element " << i << " expected " << std::hexfloat << want[i]
                << " got " << got[i] << '\n';
      throw std::runtime_error("FP32 or guard mismatch");
    }
  }
}

void exercise(Context first, Context second, const std::vector<std::size_t> &sizes, double alpha) {
  constexpr float values[] = {0.f, -0.f, 1.f, -1.f, 3.f, 7.f, 11.f, -0.7f, INFINITY, -INFINITY,
                              NAN, 0x1p-149f, 0x1p-126f, 0x1.fffffep127f, -0x1.fffffep127f, 1.3f};
  std::vector<std::size_t> offsets;
  std::size_t total = 8;
  for (auto n : sizes) {
    offsets.push_back(total);
    total += (n + 15) / 4 * 4;
  }
  std::vector<float> x(total, -51.f), y(total, -52.f), z(total, -53.f);
  Buffer old(x), a(x), b(y), c(z);
  checked(cudaStreamSynchronize(nullptr));
  auto view = [&](const Buffer &s, std::size_t i, int shift) {
    return Tensor(static_cast<float *>(s.data.get()) + offsets[i] + shift, {sizes[i]},
                  DataType::kFloat32, first.device);
  };
  Op::Args original;
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    auto t = view(old, i, 0);
    original.self.push_back(t);
    original.other.push_back(t);
    original.third.push_back(t);
  }
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Op>(first, original, {alpha});
  require(plan.provider_id() == "hygon.dtk.foreach_addcdiv_scalar.f32" &&
              !plan.workspace_size_in_bytes() && !plan.capture_safe(), "unexpected plan");
  auto missing = first;
  missing.stream = nullptr;
  require(!plan.run_if_supported(missing, original, {alpha}) &&
              !registry.can_prepare<Op>(first, original, {1e100}) &&
              !registry.can_prepare<Op>(first, original, {INFINITY}), "invalid stream or alpha");
  if (alpha == 0.)
    require(!plan.run_if_supported(first, original, {-alpha}), "coefficient sign changed");
  if (sizes.size() > 1 && sizes.front() > 1 && sizes.front() == sizes.back()) {
    auto bad = original;
    bad.third.pop_back();
    bad.third.push_back(bad.self.front());
    require(!plan.run_if_supported(first, bad, {alpha}), "cross-entry read");
    bad.third.pop_back();
    bad.third.push_back(view(old, sizes.size() - 1, 1));
    require(!plan.run_if_supported(first, bad, {alpha}), "partial alias");
    bad.third.pop_back();
    bad.third.push_back(original.third.back());
    bad.self.pop_back();
    bad.self.push_back(original.self.front());
    require(!plan.run_if_supported(first, bad, {alpha}), "overlapping writes");
  }
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(first.stream)));
  compare(old, x);

  // Rebind the same plan across streams, storage alignment and alias patterns.
  for (int shift : {0, 1, 2, 3, 0}) {
    const auto &ctx = shift ? second : first;
    Op::Args args;
    auto ax = x, by = y, cz = z;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      auto dst = view(a, i, shift == 1);
      args.self.push_back(dst);
      args.other.push_back(i & 1 ? dst : view(b, i, shift == 2));
      args.third.push_back(i & 2 ? dst : view(c, i, shift == 3));
      for (std::size_t j = 0; j < sizes[i]; ++j) {
        const auto k = offsets[i] + j;
        ax[k + (shift == 1)] = values[(j / 256 + i) % 16];
        by[k + (shift == 2)] = values[j / 16 % 16];
        cz[k + (shift == 3)] = values[j % 16];
      }
    }
    a.reset(ax);
    b.reset(by);
    c.reset(cz);
    checked(cudaStreamSynchronize(nullptr));
    plan.call(ctx, args);
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      for (std::size_t j = 0; j < sizes[i]; ++j) {
        const auto k = offsets[i] + j;
        float &v = ax[k + (shift == 1)];
        const float num = i & 1 ? v : by[k + (shift == 2)];
        const float den = i & 2 ? v : cz[k + (shift == 3)];
        v = std::fma(static_cast<float>(alpha), num / den, v);
      }
    }
    compare(a, ax, true);
    compare(b, by);
    compare(c, cz);
    compare(old, x);
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    int count = 0;
    char bus[64]{};
    checked(cudaGetDeviceCount(&count));
    require(count == 1, "isolate one device");
    checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    require(argc == 2 && !strcasecmp(bus, argv[1]), "expected PCI address");
    checked(cudaSetDevice(0));
    Stream a, b;
    Context first(Device(Device::Type::kHygon, 0)), second(first.device);
    first.stream = a.handle;
    second.stream = b.handle;
    exercise(first, second, {0, 0}, -0.);
    exercise(first, second, {65536, 1, 0, 65535, 65537, 65536}, 0.);
    std::vector<std::size_t> mixed(66, 1028);
    mixed[1] = 0;
    mixed[2] = 131072;
    exercise(first, second, mixed, -0.123456789);
    // Exercise the bounded grid with one long row and several short aliases.
    exercise(first, second, {1024, 4194304, 1024, 1024, 1024}, -0.123456789);
    for (double alpha : {-0., 1., -0.123456789, 0x1.fffffep127})
      exercise(first, second, {262144, 65536, 65536, 262144}, alpha);
    std::cout << "PASS Hygon foreach Addcdiv " << bus << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
