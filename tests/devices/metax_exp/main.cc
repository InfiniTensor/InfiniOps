#include <infini/ops/contracts/exp.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"

#include <cmath>
#include <iostream>
#include <limits>

namespace {
unsigned launches = 0;
mcStream_t last_stream = nullptr;
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                           size_t bytes, mcStream_t stream) {
  ++launches;
  last_stream = stream;
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::Exp;

// Use device expf as the oracle, including its behavior in the subnormal range.
__global__ void reference(const float *src, float *dst, unsigned count) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = expf(src[i]);
}

void exercise(const sdk::Registry &registry, Context ctx, unsigned rows, unsigned width) {
  const unsigned count = rows * width;
  const Tensor::Shape shape{rows, width};
  const std::vector<float> edge{
      -INFINITY, INFINITY, -0.f, 0.f, NAN, -104.f, -103.97f, -103.f, -100.f, -90.f,
      -87.34f, -87.33f, 88.72f, 88.73f, std::numeric_limits<float>::lowest(),
      std::numeric_limits<float>::max(), std::numeric_limits<float>::denorm_min()};
  std::vector<float> data(count + rows + 12), guard(data.size(), -123.f);
  for (unsigned i = 0; i < data.size(); ++i)
    data[i] = i % 257 < edge.size() ? edge[i % 257] : -float(i % 8191) / 128.f;

  const auto view = [&](Buffer &buf, unsigned offset) {
    return Tensor(static_cast<float *>(buf.storage.get()) + offset, shape, DataType::kFloat32,
                  ctx.device);
  };
  Buffer initial(data), untouched(guard);
  const auto x = view(initial, 4), y = view(untouched, 4);
  auto plan = registry.prepare<Op>(ctx, {x, y}, {});
  require(plan.provider_id() == std::string("metax.maca.exp:") + Op::hash, "wrong provider");
  const auto before = launches;
  if (count > 1) {
    const auto partial = view(initial, 5);
    require(!registry.can_prepare<Op>(ctx, {x, partial}, {}) &&
            !plan.run_if_supported(ctx, {x, partial}, {}), "partial overlap");
    Tensor strided(initial.storage.get(), shape, DataType::kFloat32, ctx.device,
                   {std::ptrdiff_t(width + 1), 1});
    require(!registry.can_prepare<Op>(ctx, {strided, y}, {}) &&
            !registry.can_prepare<Op>(ctx, {y, strided}, {}), "strided tensor");
  }
  require(launches == before, "invalid binding launched");

  Stream other;
  const auto original = static_cast<mcStream_t>(ctx.stream);
  for (unsigned binding : {0, 1, 2, 3, 4, 5, 0}) {
    const auto stream = binding & 1 ? other.value : original;
    ctx.stream = stream;
    const bool alias = binding >= 4;
    const unsigned in = binding == 1 || binding == 5 ? 5 : binding == 3 ? 7 : 4;
    const unsigned out = alias ? in : binding == 2 || binding == 3 ? 5 : 4;
    Buffer src(data), dst(guard), expected(alias ? data : guard);
    if (count) {
      reference<<<(count + 127) / 128, 128, 0, stream>>>(
          static_cast<const float *>(src.storage.get()) + in,
          static_cast<float *>(expected.storage.get()) + out, count);
      check(mcPeekAtLastError());
    }
    const auto start = launches;
    plan.run(ctx, {view(src, in), view(alias ? src : dst, out)});
    check(mcStreamSynchronize(stream));
    require(launches == start + (count != 0) && (!count || last_stream == stream),
            "unexpected launch count or stream");
    require((alias ? src : dst).matches(expected.read()), "expf bits or output guards");
    require((alias ? dst : src).matches(alias ? guard : data), "read-only storage changed");
  }
  require(initial.matches(data) && untouched.matches(guard), "stale binding modified");
}
} // namespace

int main(int argc, char **argv) try {
  int count = 0;
  char bus[64]{};
  check(mcGetDeviceCount(&count));
  require(count == 1 && argc == 2, "isolate one device and specify its PCI bus ID");
  check(mcDeviceGetPCIBusId(bus, sizeof(bus), 0));
  require(!std::strcmp(bus, argv[1]), "unexpected device");
  check(mcSetDevice(0));
  const Device device(Device::Type::kMetax, 0);
  infini::rt::set_runtime_device_type(device.type());
  Stream stream;
  Context ctx(device);
  ctx.stream = stream.value;
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();
  exercise(registry, ctx, 0, 4096);
  exercise(registry, ctx, 1, 1);
  for (unsigned width : {127, 256, 257, 4095, 4096, 4097})
    exercise(registry, ctx, 512, width);
  // Cross the 65535-block grid cap with a partial second pass.
  exercise(registry, ctx, 4096, 4097);
  std::cout << "PASS MetaX Exp device expf, aliases, stream and address rebinding\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
