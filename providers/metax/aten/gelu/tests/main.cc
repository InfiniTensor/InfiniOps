#include "../../../../../tests/devices/metax_device_fixture.h"
#include <infini/ops/contracts/gelu.h>
#ifdef GELU_ATTACH
#include <infini/ops/local_providers.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using G = contracts::Gelu;
constexpr char id[] = "metax.aten.gelu";
constexpr auto bf = DataType::kBFloat16;
constexpr auto fp = DataType::kFloat32;
constexpr auto half = DataType::kFloat16;
constexpr auto dbl = DataType::kFloat64;

double reference(double x, bool tanh) {
  if (!tanh) return x * 0.5 * std::erfc(-x / std::sqrt(2.));
  return x * 0.5 * (1 + std::tanh(std::sqrt(2 / std::acos(-1.)) * (x + 0.044715 * x * x * x)));
}

template<class T> T read(const unsigned char *p) {
  T value;
  std::memcpy(&value, p, sizeof(value));
  return value;
}

struct Data {
  DataType type;
  size_t bytes;
  std::vector<unsigned char> host;
  std::unique_ptr<void, decltype(&mcFree)> dev{nullptr, mcFree};
  Data(size_t n, DataType t) : type(t), bytes(t == dbl ? 8 : t == fp ? 4 : 2),
                              host(n * bytes + 64, 0xa5) {
    void *p{};
    check(mcMalloc(&p, host.size()));
    dev.reset(p);
  }
  void *address(size_t off) const { return static_cast<unsigned char *>(dev.get()) + off; }
  void upload() const { check(mcMemcpy(dev.get(), host.data(), host.size(), mcMemcpyHostToDevice)); }
  auto download() const {
    auto v = host;
    check(mcMemcpy(v.data(), dev.get(), v.size(), mcMemcpyDeviceToHost));
    return v;
  }
  double value(const unsigned char *p) const {
    if (type == dbl) return read<double>(p);
    if (type == fp) return read<float>(p);
    if (type == half) return read<_Float16>(p);
    const auto bits = uint32_t(read<uint16_t>(p)) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
  }
};

bool close(double expected, double got, DataType t) {
  if (!std::isfinite(expected))
    return std::isnan(expected) ? std::isnan(got) : got == expected;
  if (!std::isfinite(got)) return false;
  const auto rel = t == bf ? 0.004 : t == half ? 0.0005 : t == fp ? 2e-6 : 2e-13;
  return std::abs(expected - got) <= (t == dbl ? 2e-13 : 2e-6) + rel * std::abs(expected);
}

void exercise(const sdk::Registry &reg, Context ctx, const Context &other, DataType type, bool tanh) {
  constexpr size_t n = 65536;
  Data x(n, type), y(n, type);
  auto args = [&](size_t off) -> G::Args {
    return {Tensor(x.address(off), {1, 256, 256}, type, ctx.device),
            Tensor(y.address(off), {1, 256, 256}, type, ctx.device)};
  };
  const auto a = args(16);
  auto plan = reg.prepare<G>(ctx, a, {tanh}, Policy{id});
  require(plan.provider_id() == id && !plan.workspace_size_in_bytes(), "explicit variant");
  require(!reg.can_prepare<G>(ctx, {a.input, a.input}, {tanh}, Policy{id}), "exact alias");
  require(!plan.run_if_supported(ctx, {a.input, args(16 + x.bytes).input}, {tanh}), "partial alias");
  require(!plan.run_if_supported(ctx, a, {!tanh}), "mode changed");
  auto none = ctx;
  none.stream = nullptr;
  require(!reg.can_prepare<G>(none, a, {tanh}, Policy{id}) &&
          !plan.run_if_supported(none, a, {tanh}), "null stream");
  Tensor reshape(y.address(16), {1, 128, 512}, type, ctx.device);
  require(!reg.can_prepare<G>(ctx, {a.input, reshape}, {tanh}, Policy{id}), "shape mismatch");
  Tensor changed(x.address(16), {1, 128, 512}, type, ctx.device);
  require(!plan.run_if_supported(ctx, {changed, reshape}, {tanh}), "changed metadata");
  Tensor transposed(x.address(16), {1, 256, 256}, type, ctx.device, {65536, 1, 256});
  require(!reg.can_prepare<G>(ctx, {transposed, a.out}, {tanh}, Policy{id}), "strided input");
  Tensor strided(y.address(16), {1, 256, 256}, type, ctx.device, {65536, 1, 256});
  require(!reg.can_prepare<G>(ctx, {a.input, strided}, {tanh}, Policy{id}), "strided output");

  if (type == fp && !tanh) {
    mcCtx_t primary{}, alternate{};
    check(mcCtxGetCurrent(&primary));
    check(mcCtxCreate(&alternate, 0, ctx.device.index()));
    {
      Stream stream;
      auto foreign = ctx;
      foreign.stream = stream.value;
      require(!plan.run_if_supported(foreign, a, {tanh}), "changed context");
      check(mcCtxSetCurrent(primary));
      require(!reg.can_prepare<G>(foreign, a, {tanh}, Policy{id}), "foreign prepare");
      require(!plan.run_if_supported(foreign, a, {tanh}), "foreign rebind");
      check(mcCtxSetCurrent(alternate));
    }
    check(mcCtxDestroy(alternate));
    check(mcCtxSetCurrent(primary));
    check(mcGetLastError());
  }

  for (int pass = 0; pass < 2; ++pass) {
    const auto &current = pass ? other : ctx;
    const size_t off = 16 + pass * x.bytes;
    for (size_t i = 0; i < n; ++i) {
      auto *p = x.host.data() + off + i * x.bytes;
      const auto bits = uint16_t(pass ? n - i - 1 : i);
      if (x.bytes == 2) {
        std::memcpy(p, &bits, 2);
      } else {
        const double special[] = {-0., 0., INFINITY, -INFINITY, NAN, -1e20, 1e20, -2., 2.};
        const double v = bits < 9 ? special[bits] : (int(bits) - 32768) / 4096.;
        const float f = v;
        if (type == fp) std::memcpy(p, &f, 4);
        else std::memcpy(p, &v, 8);
      }
    }
    x.upload();
    y.upload();
    plan.run(current, args(off));
    check(mcStreamSynchronize(static_cast<mcStream_t>(current.stream)));
    require(x.host == x.download(), "input mutation");
    auto out = y.download();
    size_t wrong = 0;
    for (size_t i = 0; i < n; ++i) {
      const auto byte = off + i * x.bytes;
      const auto input = x.value(x.host.data() + byte);
      const auto got = y.value(out.data() + byte);
      const auto ref = reference(input, tanh);
      if (!close(ref, got, type) && ++wrong <= 3)
        std::cerr << "input=" << input << " got=" << got << " ref=" << ref << '\n';
    }
    std::cout << "type=" << int(type) << " tanh=" << tanh << " pass=" << pass
              << " count=" << n << " wrong=" << wrong << std::endl;
    require(!wrong, "reference mismatch");
    std::fill_n(out.begin() + off, n * y.bytes, 0xa5);
    require(out == y.host, "guard mutation");
  }
}

#ifdef GELU_ATTACH
// Import the installed primary through its typed next SDK registration.
// Test both selection policies in a single registry, without changing the SDK.
void assemble(sdk::Registry &reg) {
  const auto &installed = sdk::global_registry();
  constexpr auto device = Device::Type::kMetax;
  const auto primary = installed.default_id<G>(device);
  require(primary == std::string("pilot.metax.gelu.0:") + G::hash, "installed MACA default");
  const auto &provider = installed.registration(primary).typed<G>(installed);
  require(!provider.composition, "expected a direct MACA provider");
  reg.add<G>(provider.value);
  reg.set_default<G>(device, primary);
  sdk::register_local_providers(reg);
  reg.freeze();
  require(reg.default_id<G>(device) == primary, "default changed after registration");
  std::cout << "default=" << primary << " explicit=" << id << std::endl;
}
#endif

void routing(const sdk::Registry &reg, Context ctx) {
  Buffer x({-2, 0, 99, 1, 2}), y({-7, -7, -7, -7, -7});
  const G::Args empty{Tensor(x.storage.get(), {0}, fp, ctx.device),
                      Tensor(y.storage.get(), {0}, fp, ctx.device)};
  reg.prepare<G>(ctx, empty, {}, Policy{id}).run(ctx, empty);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(y.matches({-7, -7, -7, -7, -7}), "empty write");
  Buffer padded({-7, -7, -7, -7, -7, -7});
  const G::Args rows{Tensor(x.storage.get(), {2, 2}, fp, ctx.device, {3, 1}),
                     Tensor(padded.storage.get(), {2, 2}, fp, ctx.device, {4, 1})};
  reg.prepare<G>(ctx, rows, {}, Policy{id}).run(ctx, rows);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  const auto actual = padded.read();
  const auto original = x.read();
  for (size_t i = 0; i < actual.size(); ++i)
    require(i == 2 || i == 3 ? actual[i] == -7 :
            close(reference(original[i < 2 ? i : i - 1], false), actual[i], fp), "padded result");
#ifdef GELU_ATTACH
  const G::Args a{Tensor(x.storage.get(), {2, 2}, fp, ctx.device, {1, 3}),
                  Tensor(y.storage.get(), {2, 2}, fp, ctx.device, {1, 3})};
  require(!reg.can_prepare<G>(ctx, a, {}, Policy{id}), "unexpected layout support");
  auto fallback = reg.prepare<G>(ctx, a, {});
  require(fallback.provider_id() == std::string("pilot.metax.gelu.0:") + G::hash, "default");
  fallback.run(ctx, a);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  const auto result = y.read();
  const auto input = x.read();
  for (size_t i = 0; i < input.size(); ++i)
    require(i == 2 ? result[i] == -7 : close(reference(input[i], false), result[i], fp), "fallback");
#endif
}
} // namespace

int main() try {
  check(mcSetDevice(0));
  Device device(Device::Type::kMetax, 0);
  infini::rt::set_runtime_device_type(device.type());
  Stream a, b;
  Context ctx(device), other(device);
  ctx.stream = a.value;
  other.stream = b.value;
#ifdef GELU_ATTACH
  sdk::Registry reg;
  assemble(reg);
#else
  const auto &reg = sdk::global_registry();
#endif
  require(!reg.has_default(G::key, device.type()) || reg.default_id<G>(device.type()) != id,
          "variant became implicit default");
  routing(reg, ctx);
  for (auto type : {bf, half, fp, dbl})
    for (bool tanh : {false, true}) exercise(reg, ctx, other, type, tanh);
  std::cout << "GELU PASS\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
