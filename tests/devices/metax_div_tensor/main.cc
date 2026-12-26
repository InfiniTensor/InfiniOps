#include <infini/ops/contracts/div_tensor.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"

#include <cmath>
#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::DivTensor;
using Shape = Tensor::Shape;

unsigned launches, blocks;
bool inject, stale;
mcStream_t submitted;
const void *entry;
mcError_t status;
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                          size_t bytes, mcStream_t stream) {
  ++launches;
  blocks = grid.x;
  entry = fn;
  submitted = stream;
  if (inject) block.x = 0;
  return status = __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

extern "C" mcError_t __real_mcCtxGetId(mcCtx_t, unsigned long long *);
extern "C" mcError_t __wrap_mcCtxGetId(mcCtx_t context, unsigned long long *id) {
  const auto result = __real_mcCtxGetId(context, id);
  if (stale && result == mcSuccess) *id ^= 1;
  return result;
}

namespace {
float as_float(std::uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

Tensor view(const Context &ctx, const Buffer &buf, const Shape &shape, size_t offset = 0) {
  return Tensor(static_cast<float *>(buf.storage.get()) + offset, shape, DataType::kFloat32, ctx.device);
}

enum class Alias { None, Left, Right, Both };

void arithmetic(const sdk::Registry &reg, const Context &ctx, size_t n, bool scalar, Alias alias,
                size_t offset, float divisor) {
  const float values[] = {0.f, -0.f, 1.f, -3.f, 7.f, as_float(1), as_float(0x80000001),
                          as_float(0x007fffff), as_float(0x00800000), as_float(0x7f7fffff),
                          as_float(0xff7fffff), INFINITY, -INFINITY, as_float(0x7fc01111),
                          as_float(0xff801234), 0.1f};
  std::vector<float> x(n + 8, -51.f), y((scalar ? 1 : n) + 8, -52.f), z(n + 8, -53.f);
  for (size_t i = 0; i < n; ++i) {
    x[offset + i] = values[i % 16];
    if (!scalar) y[offset + i] = values[(i / 16) % 16];
  }
  if (scalar) y[offset] = divisor;
  Buffer a(x), b(y), c(z);
  const auto lhs = view(ctx, a, {n}, offset);
  const auto rhs = alias == Alias::Both ? lhs : view(ctx, b, scalar ? Shape{} : Shape{n}, offset);
  const auto dst = alias == Alias::None ? view(ctx, c, {n}, offset) : alias == Alias::Right ? rhs : lhs;
  const Op::Args args{lhs, rhs, dst};
  auto plan = reg.prepare<Op>(ctx, args, {});
  require(plan.provider_id() == std::string("metax.maca.div_tensor:") + Op::hash, "provider");
  require(!plan.workspace_size_in_bytes() && !plan.capture_safe(), "plan capabilities");
  launches = 0;
  plan.call(ctx, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(launches == (n ? 1 : 0) && (!n || submitted == ctx.stream), "submission");
  const auto &out = alias == Alias::None ? c : alias == Alias::Right ? b : a;
  auto expected = alias == Alias::None ? z : alias == Alias::Right ? y : x;
  const auto actual = out.read();
  for (size_t i = offset; i < offset + n; ++i) {
    const float den = scalar ? divisor : alias == Alias::Both ? x[i] : y[i];
    expected[i] = static_cast<float>(double(x[i]) / double(den));
    if (std::isnan(expected[i]) && std::isnan(actual[i])) expected[i] = actual[i];
  }
  require(!std::memcmp(actual.data(), expected.data(), out.bytes), "division or guard mismatch");
  require((&out == &a || a.matches(x)) && (&out == &b || b.matches(y)) && (&out == &c || c.matches(z)),
          "read-only storage changed");
}

void broadcast(const sdk::Registry &reg, const Context &ctx) {
  Buffer a({9, 8, 7, 6, 5, 4}), b({2, -4}), c({1, 1, 1, 1, 1, 1});
  const auto x = view(ctx, a, {1, 2, 1, 3}), y = view(ctx, b, {2, 1, 1});
  auto plan = reg.prepare<Op>(ctx, {x, y, x}, {});
  plan.call(ctx, {x, y, x});
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(a.matches({4.5f, 4.f, 3.5f, -1.5f, -1.25f, -1.f}), "broadcast");
  const auto z = view(ctx, c, {1, 2, 1, 3});
  reg.prepare<Op>(ctx, {y, x, z}, {}).call(ctx, {y, x, z});
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(c.matches({2.f/4.5f, .5f, 2.f/3.5f, 4.f/1.5f, 3.2f, 4.f}), "expanded numerator");
  require(!reg.can_prepare<Op>(ctx, {x, view(ctx, b, {2}), z}, {}), "bad broadcast");
  auto high = view(ctx, a, {1, 1, 1, 1, 6});
  require(!reg.can_prepare<Op>(ctx, {high, high, high}, {}), "rank");
  Tensor strided(a.storage.get(), {2, 3}, DataType::kFloat32, ctx.device, {1, 2});
  require(!reg.can_prepare<Op>(ctx, {strided, strided, strided}, {}), "layout");
}

void bindings(const sdk::Registry &reg, const Context &ctx) {
  constexpr size_t n = 65536;
  Buffer a(std::vector<float>(n + 1, 8.f)), b({2.f});
  auto x = view(ctx, a, {n}), y = view(ctx, b, {});
  auto plan = reg.prepare<Op>(ctx, {x, y, x}, {});
  launches = 0;
  auto shifted = view(ctx, a, {n}, 1);
  require(!reg.can_prepare<Op>(ctx, {x, y, shifted}, {}) &&
          !plan.run_if_supported(ctx, {x, y, shifted}, {}), "partial alias");
  require(!reg.can_prepare<Op>(ctx, {x, view(ctx, a, {}), x}, {}), "scalar overlaps output");
  stale = true;
  require(!plan.run_if_supported(ctx, {x, y, x}, {}), "stale context ID");
  stale = false;
  mcCtx_t owner{}, other{};
  check(mcCtxGetCurrent(&owner));
  check(mcCtxCreate(&other, 0, 0));
  {
    Stream foreign;
    auto alt = ctx;
    alt.stream = foreign.value;
    Buffer fresh(std::vector<float>(n, 8.f)), den({2.f});
    auto p = view(alt, fresh, {n}), q = view(alt, den, {});
    require(reg.can_prepare<Op>(alt, {p, q, p}, {}) && !plan.run_if_supported(alt, {p, q, p}, {}),
            "cross-context reuse");
    check(mcCtxSetCurrent(owner));
    require(!reg.can_prepare<Op>(alt, {x, y, x}, {}) && !plan.run_if_supported(alt, {x, y, x}, {}),
            "foreign stream");
    check(mcCtxSetCurrent(other));
  }
  check(mcCtxDestroy(other));
  check(mcCtxSetCurrent(owner));
  require(!launches, "rejected binding submitted");
  Stream rebound;
  auto live = ctx;
  live.stream = rebound.value;
  const void *packed = nullptr;
  for (unsigned offset : {0, 1}) {
    Buffer fresh(std::vector<float>(n + 1, 8.f)), den({1.f, -4.f});
    auto p = view(live, fresh, {n}, offset), q = view(live, den, {}, 1);
    launches = 0;
    auto fails = [&]() {
      try {
        plan.call(live, {p, q, p});
      } catch (const std::runtime_error &) {
        return true;
      }
      return false;
    };
    inject = true;
    require(fails() && launches == 1 && status != mcSuccess, "launch failure lost");
    inject = false;
    require(mcPeekAtLastError() == status && fails() && launches == 1, "pending error resubmitted");
    require(mcGetLastError() == status, "pending error cleared");
    check(mcStreamSynchronize(rebound.value));
    require(fresh.matches(std::vector<float>(n + 1, 8.f)), "failed call wrote output");
    plan.call(live, {p, q, p});
    check(mcStreamSynchronize(rebound.value));
    require(launches == 2 && blocks == (offset ? 256 : 64) && submitted == live.stream, "wrong route");
    if (!offset) packed = entry;
    else require(packed != entry, "alignment not rebound");
    std::vector<float> expected(n + 1, -2.f);
    expected[offset ? 0 : n] = 8.f;
    require(fresh.matches(expected), "rebound result");
  }
}
} // namespace

int main(int argc, char **argv) {
  int count;
  check(mcGetDeviceCount(&count));
  require(count == 1, "isolate one device");
  char bus[64]{};
  check(mcDeviceGetPCIBusId(bus, sizeof(bus), 0));
  require(argc == 2 && !std::strcmp(bus, argv[1]), "unexpected PCI bus ID");
  std::cout << "visible=1 PCI=" << bus << std::endl;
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
  broadcast(reg, ctx);
  for (size_t offset : {0, 1}) {
    for (size_t n : {0, 1, 3, 4, 255, 256, 257, 1023, 1024, 1025, 65536, 65539}) {
      for (auto alias : {Alias::None, Alias::Left, Alias::Right, Alias::Both})
        arithmetic(reg, ctx, n, false, alias, offset, 1.f);
      for (auto alias : {Alias::None, Alias::Left})
        arithmetic(reg, ctx, n, true, alias, offset, -3.f);
    }
    for (float den : {0.f, -0.f, as_float(1), as_float(0x00800000), as_float(0x7f7fffff),
                      INFINITY, -INFINITY, as_float(0xff801234), 0.1f, 8.f})
      arithmetic(reg, ctx, 1024, true, Alias::Left, offset, den);
  }
  std::cout << "PASS MetaX DivTensor bindings, errors, broadcast, aliases and FP32 extremes\n";
}
