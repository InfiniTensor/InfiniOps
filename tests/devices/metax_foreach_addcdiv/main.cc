#include <infini/ops/contracts/foreach_addcdiv_scalar.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"

#include <cmath>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::ForeachAddcdivScalar;
unsigned launches, blocks;
mcStream_t submitted;
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                          size_t bytes, mcStream_t stream) {
  ++launches;
  blocks = grid.x * grid.y;
  submitted = stream;
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

namespace {
Tensor view(const Context &ctx, Buffer &b, size_t n, size_t offset = 0) {
  return Tensor(static_cast<float *>(b.storage.get()) + offset, {n}, DataType::kFloat32, ctx.device);
}

void bindings(const sdk::Registry &reg, Context ctx) {
  constexpr size_t n = 65536;
  const std::vector<float> initial(2 * n + 8, 11.f);
  Buffer old(initial);
  auto x = view(ctx, old, n), y = view(ctx, old, n, n);
  Op::Args args{{x, y}, {x, y}, {x, y}};
  auto plan = reg.prepare<Op>(ctx, args, {-0.});
  require(plan.provider_id() == "metax.maca.foreach_addcdiv_scalar.f32" &&
          !plan.workspace_size_in_bytes() && !plan.capture_safe(), "plan");
  auto shifted = view(ctx, old, n, 1);
  launches = 0;
  require(!plan.run_if_supported(ctx, args, {0.}) &&
          !plan.run_if_supported(ctx, {{x, y}, {shifted, y}, {x, y}}, {-0.}) &&
          !plan.run_if_supported(ctx, {{x, y}, {x, y}, {y, x}}, {-0.}) &&
          !reg.can_prepare<Op>(ctx, args, {1e100}) &&
          !reg.can_prepare<Op>(ctx, args, {INFINITY}), "contract rejection");
  auto missing = ctx;
  missing.stream = nullptr;
  require(!plan.run_if_supported(missing, args, {-0.}) && !launches, "unexpected launch");
  auto update = reg.prepare<Op>(ctx, args, {-0.25});
  Stream second;
  auto live = ctx;
  live.stream = second.value;
  for (unsigned misaligned : {0, 1, 2, 3, 0}) {
    Buffer a(initial), b(initial), c(initial);
    const size_t off = misaligned == 1;
    Op::Args rebound{{view(ctx, a, n), view(ctx, a, n, n + off)},
                     {view(ctx, b, n), view(ctx, b, n, n + (misaligned == 2))},
                     {view(ctx, c, n), view(ctx, c, n, n + (misaligned == 3))}};
    launches = 0;
    const auto &current = misaligned ? live : ctx;
    update.call(current, rebound);
    check(mcStreamSynchronize(static_cast<mcStream_t>(current.stream)));
    require(launches == 1 && submitted == current.stream && blocks == (misaligned ? 2 : 128),
            "binding or route");
    auto expected = initial;
    for (size_t i = 0; i < n; ++i) expected[i] = expected[i + n + off] = 10.75f;
    require(a.matches(expected) && b.matches(initial) && c.matches(initial) && old.matches(initial),
            "rebound storage");
  }
}

void mixed_list(const sdk::Registry &reg, Context ctx) {
  // Empty entries do not consume slots. The 65th live tensor starts a
  // second launch and shares the same coefficient, including its sign.
  constexpr size_t stride = 16396;
  std::vector<float> x(65 * stride, -1.f), y(x.size(), 3.f), z(x.size(), 11.f);
  Buffer a(x), b(y), c(z);
  Op::Args args;
  for (size_t k = 0; k <= 65; ++k) {
    const size_t n = k == 0 ? 0 : k % 2 ? 16388 : 4;
    const size_t offset = k ? (k - 1) * stride + 4 : 0;
    args.self.push_back(view(ctx, a, n, offset));
    args.other.push_back(view(ctx, b, n, offset));
    args.third.push_back(view(ctx, c, n, offset));
    for (size_t i = offset; i < offset + n; ++i)
      x[i] = std::fma(-0.7f, y[i] / z[i], x[i]);
  }
  launches = 0;
  reg.prepare<Op>(ctx, args, {-0.7}).call(ctx, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(launches == 2 && a.matches(x) && b.matches(y) && c.matches(z), "mixed list");
}

void arithmetic(const sdk::Registry &reg, Context ctx, size_t n, double alpha) {
  const float values[] = {0.f, -0.f, 1.f, -3.f, 9.f, 11.f, 0.1f, -0.7f, INFINITY, -INFINITY,
                          NAN, std::numeric_limits<float>::denorm_min(), 0x1p-126f,
                          0x1.fffffep127f, -0x1.fffffep127f, 1.3f};
  const auto stride = (n + 11) / 4 * 4;
  std::vector<float> x(stride * 4, -51.f), y(x.size(), -52.f), z(x.size(), -53.f);
  auto expected = x;
  for (size_t k = 0; k < 4; ++k) {
    for (size_t i = 0; i < n; ++i) {
      const size_t j = k * stride + 4 + i;
      x[j] = values[(i / 256) % 16];
      y[j] = values[i % 16];
      z[j] = values[(i / 16) % 16];
      const float quotient = (k & 1 ? x[j] : y[j]) / (k & 2 ? x[j] : z[j]);
      expected[j] = std::fma(static_cast<float>(alpha), quotient, x[j]);
    }
  }
  Buffer a(x), b(y), c(z);
  Op::Args args;
  for (size_t k = 0; k < 4; ++k) {
    const auto start = k * stride + 4;
    args.self.push_back(view(ctx, a, n, start));
    args.other.push_back(view(ctx, k & 1 ? a : b, n, start));
    args.third.push_back(view(ctx, k & 2 ? a : c, n, start));
  }
  launches = 0;
  reg.prepare<Op>(ctx, args, {alpha}).call(ctx, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(launches == (n ? 1 : 0), "empty list entry");
  const auto actual = a.read();
  for (size_t i = 0; i < actual.size(); ++i) {
    if (std::isnan(expected[i]) && std::isnan(actual[i])) continue;
    require(!std::memcmp(&actual[i], &expected[i], sizeof(float)), "quotient, fma or guard");
  }
  require(b.matches(y) && c.matches(z), "read-only storage");
}
} // namespace

int main(int argc, char **argv) {
  int count = 0;
  char bus[64]{};
  check(mcGetDeviceCount(&count));
  require(count == 1, "isolate one device");
  check(mcDeviceGetPCIBusId(bus, sizeof(bus), 0));
  require(argc == 2 && !std::strcmp(bus, argv[1]), "PCI mismatch");
  check(mcSetDevice(0));
  Device device(Device::Type::kMetax, 0);
  infini::rt::set_runtime_device_type(device.type());
  Stream stream;
  Context ctx(device);
  ctx.stream = stream.value;
  sdk::Registry reg;
  sdk::register_local_providers(reg);
  reg.freeze();
  bindings(reg, ctx);
  mixed_list(reg, ctx);
  for (size_t n : {0, 1, 16380, 16384, 65535, 65536, 65540, 131072})
    for (double alpha : {-0., 0., -0.123456789, 1., 0x1.fffffep127})
      arithmetic(reg, ctx, n, alpha);
  std::cout << "PASS MetaX foreach Addcdiv aliases, bindings, guards and FP32 extremes\n";
}
