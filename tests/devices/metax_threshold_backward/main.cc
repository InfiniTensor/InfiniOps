#include "../metax_device_fixture.h"
#include <infini/ops/contracts/threshold_backward.h>
#include <infini/ops/local_providers.h>

#include <cstdint>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::ThresholdBackward;
unsigned launches{};
mcStream_t last_stream{};
} // namespace

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                          size_t bytes, mcStream_t stream) {
  ++launches;
  last_stream = stream;
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

namespace {
float from_bits(std::uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

void exercise(const sdk::Registry &registry, const Context &first, const Context &second,
              size_t n, double threshold) {
  // Exercise the cross product, including signed zeros, ties, subnormals and NaN payloads.
  constexpr std::uint32_t bits[] = {
      0, 0x80000000, 1, 0x80000001, 0x00800000, 0x80800000, 0x3e7fffff,
      0x3e800000, 0x3e800001, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc01234,
      0xffc08765, 0x7f801234, 0x7f7fffff};
  std::vector<float> grad(n + 32), other(n + 32), guard(n + 32, -73.f);
  for (size_t i = 0; i < grad.size(); ++i) {
    grad[i] = from_bits(bits[i % std::size(bits)]);
    other[i] = from_bits(bits[(i / std::size(bits)) % std::size(bits)]);
  }
  Buffer g(grad), x(other);
  const auto view = [&](const Buffer &b, size_t offset) {
    return Tensor(static_cast<float *>(b.storage.get()) + offset, {n}, DataType::kFloat32, first.device);
  };
  Buffer original(guard);
  const Op::Args args{view(g, 8), view(x, 8), view(original, 8)};
  const Op::Attrs attrs{threshold};
  auto plan = registry.prepare<Op>(first, args, attrs);
  require(plan.provider_id() == std::string("metax.maca.threshold_backward:") + Op::hash, "provider");
  require(!plan.workspace_size_in_bytes(), "unexpected workspace");
  const auto before = launches;
  if (n > 1) {
    for (const auto *b : {&g, &x}) {
      for (size_t offset : {8, 9}) {
        const Op::Args alias{args.input, args.other, view(*b, offset)};
        require(!registry.can_prepare<Op>(first, alias, attrs), "accepted overlapping output");
        require(!plan.run_if_supported(second, alias, attrs), "accepted rebound overlap");
      }
    }
    const Tensor expanded(g.storage.get(), {n}, DataType::kFloat32, first.device, {0});
    require(!plan.run_if_supported(second, {expanded, args.other, args.out}, attrs), "changed strides");
  }
  require(!plan.run_if_supported(second, args, {threshold + 1}), "changed threshold");
  require(!registry.can_prepare<Op>(first, args, {std::numeric_limits<double>::infinity()}),
          "nonfinite threshold");
  require(launches == before, "rejected binding launched");

  for (unsigned pass = 0; pass < 6; ++pass) {
    const auto &ctx = pass % 2 ? second : first;
    const size_t go = 8 + (pass == 1), xo = 8 + 2 * (pass == 2), yo = 8 + 3 * (pass == 3);
    const bool shared = pass == 4;
    Buffer rebound(guard);
    Buffer &out = pass ? rebound : original;
    auto expected = guard;
    for (size_t i = 0; i < n; ++i) {
      const float control = shared ? grad[go + i] : other[xo + i];
      expected[yo + i] = control <= float(threshold) ? 0.f : grad[go + i];
    }
    const Op::Args current{view(g, go), shared ? view(g, go) : view(x, xo), view(out, yo)};
    const auto previous = launches;
    plan.run(ctx, current);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(launches == previous + (n != 0), "unexpected kernel count");
    require(!n || last_stream == ctx.stream, "stale stream");
    require(out.matches(expected), "result bits or guard");
    require(g.matches(grad) && x.matches(other), "input changed");
  }
}
} // namespace

int main() try {
  check(mcSetDevice(0));
  const Device dev(Device::Type::kMetax, 0);
  infini::rt::set_runtime_device_type(dev.type());
  Stream a, b;
  Context first(dev), second(dev);
  first.stream = a.value;
  second.stream = b.value;
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();
  for (double t : {0., 0.25, -1.})
    for (size_t n : {0, 1, 2, 3, 4, 255, 256, 257, 4095, 4096, 4097, 4098, 4099, 16384, 65536, 2097152})
      exercise(registry, first, second, n, t);
  std::cout << "PASS MetaX FP32 threshold backward launches=" << launches << '\n';
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
