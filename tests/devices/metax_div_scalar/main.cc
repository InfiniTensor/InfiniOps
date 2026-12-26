#include <infini/ops/contracts/div_scalar.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"

#include <cmath>
#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::DivScalar;

unsigned launches;
mcStream_t submitted;
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                          size_t bytes, mcStream_t stream) {
  ++launches;
  submitted = stream;
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

namespace {
float as_float(std::uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

Tensor view(const Context &ctx, const Buffer &buf, size_t n, size_t offset) {
  return Tensor(static_cast<float *>(buf.storage.get()) + offset, {n}, DataType::kFloat32, ctx.device);
}

void exercise(const sdk::Registry &reg, Context ctx, mcStream_t alternate, size_t n, double divisor) {
  const Op::Attrs attrs{divisor};
  const std::vector<float> guard(n + 12, -51.f);
  Buffer original(guard), destination(guard);
  const auto x = view(ctx, original, n, 4), y = view(ctx, destination, n, 4);
  auto plan = reg.prepare<Op>(ctx, {x, y}, attrs);
  require(plan.provider_id() == std::string("metax.maca.div_scalar:") + Op::hash, "wrong provider");

  launches = 0;
  if (n) {
    // Even a caller implementing div_ must use a disjoint temporary for DivScalar.
    const auto reject = [&](const Tensor &src, const Tensor &dst) {
      require(!reg.can_prepare<Op>(ctx, {src, dst}, attrs) &&
              !plan.run_if_supported(ctx, {src, dst}, attrs), "accepted overlapping storage");
    };
    reject(x, x);
    if (n > 1) {
      auto shifted = view(ctx, original, n, 5);
      reject(x, shifted);
      reject(shifted, x);
    }
  }
  const double changed = divisor == 0. ? -divisor : std::nextafter(divisor, 0.);
  if (std::isfinite(divisor))
    require(!plan.run_if_supported(ctx, {x, y}, {changed}), "changed divisor representation");
  require(launches == 0, "rejected call submitted work");

  const float values[] = {0.f, -0.f, 1.f, -3.f, 5.f, as_float(1), as_float(0x80000001),
                          as_float(0x007fffff), as_float(0x00800000), as_float(0x7f7fffff),
                          as_float(0xff7fffff), INFINITY, -INFINITY, as_float(0x7fc01111),
                          as_float(0xff801234), 0.1f};
  const auto first = ctx.stream;
  for (unsigned binding = 0; binding < 4; ++binding) {
    const size_t src = 4 + (binding & 1), dst = 4 + (binding >> 1);
    ctx.stream = binding % 2 ? alternate : first;
    auto input = guard, expected = guard;
    for (size_t i = 0; i < n; ++i) {
      input[src + i] = values[(i + binding) % 16];
      // Round the divisor first, then compute the quotient without a rounded reciprocal.
      expected[dst + i] = static_cast<float>(double(input[src + i]) / double(float(divisor)));
    }
    Buffer a(input), b(guard);
    launches = 0;
    plan.call(ctx, {view(ctx, a, n, src), view(ctx, b, n, dst)});
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(launches == (n ? 1 : 0) && (!n || submitted == ctx.stream), "wrong stream or launch count");
    require(a.matches(input), "dividend or guard modified");
    const auto actual = b.read();
    for (size_t i = dst; i < dst + n; ++i)
      if (std::isnan(expected[i]) && std::isnan(actual[i])) expected[i] = actual[i];
    require(!std::memcmp(actual.data(), expected.data(), b.bytes), "direct quotient or guard mismatch");
  }
  require(original.matches(guard) && destination.matches(guard), "stale binding modified");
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
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.value;
  sdk::Registry reg;
  sdk::register_local_providers(reg);
  reg.freeze();
  for (size_t n : {0, 1, 3, 4, 255, 256, 257, 1023, 1024, 1025, 65536, 65539})
    exercise(reg, ctx, second.value, n, 3.);
  for (double d : {0., -0., 8., -3., 0.1, 1. + 0x1p-24, double(as_float(1)),
                   double(as_float(0x007fffff)), double(as_float(0x00800000)), double(as_float(0x7f7fffff)),
                   double(INFINITY), double(-INFINITY), double(as_float(0xffc01234))})
    exercise(reg, ctx, second.value, 1024, d);
  std::cout << "PASS MetaX DivScalar direct division, alias rejection and stream/address rebinding\n";
}
