#include "../metax_device_fixture.h"
#include <infini/ops/contracts/max_pool2d_backward.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::MaxPool2dBackward;
constexpr auto fp = DataType::kFloat32;

void check_streams(Context ctx, bool padded, bool strided, bool implicit_stride) {
  const auto &registry = sdk::global_registry();
  const std::size_t w = padded ? 4 : 5;
  const auto pitch = w + strided;
  const auto cells = w * pitch;
  const auto inf = std::numeric_limits<float>::infinity();
  // The first plane's maximum lies in all four overlapping 3x3 windows.
  // The 2x2 windows omit the final row and column in floor mode.
  std::vector<float> x(2 * w * w, 0.f);
  const std::vector<std::int64_t> saved = padded
      ? std::vector<std::int64_t>{5, 5, 5, 5, 0, 2, 8, 10}
      : std::vector<std::int64_t>{6, 2, 15, 18, 0, 8, 10, 12};
  for (std::size_t i = 0; i < saved.size(); ++i)
    x[i / 4 * w * w + saved[i]] = 1.f;
  const std::vector<float> go{1.f, 2.f, -4.f, 0.5f, inf, -inf, NAN, -0.f};
  std::vector<float> guard(2 * cells, -91.f);
  auto expected = guard;
  for (std::size_t i = 0; i < expected.size(); ++i)
    if (i % pitch < w) expected[i] = 0.f;
  for (std::size_t i = 0; i < saved.size(); ++i)
    expected[(i / 4 * w + saved[i] / w) * pitch + saved[i] % w] += go[i];

  Buffer input(x), dy(go), dx(guard);
  void *ptr = nullptr;
  check(mcMalloc(&ptr, saved.size() * sizeof(std::int64_t)));
  std::unique_ptr<void, decltype(&mcFree)> indices(ptr, mcFree);
  check(mcMemcpy(ptr, saved.data(), saved.size() * sizeof(std::int64_t), mcMemcpyHostToDevice));
  const Tensor::Strides strides{std::ptrdiff_t(2 * cells), std::ptrdiff_t(cells),
                                std::ptrdiff_t(pitch), 1};
  Op::Args args{{dy.storage.get(), {1, 2, 2, 2}, fp, ctx.device},
                {input.storage.get(), {1, 2, w, w}, fp, ctx.device},
                {ptr, {1, 2, 2, 2}, DataType::kInt64, ctx.device},
                {dx.storage.get(), {1, 2, w, w}, fp, ctx.device, strides}};
  const int k = padded ? 3 : 2;
  const int pad = padded ? 1 : 0;
  Op::Attrs attrs{{k, k}, {2, 2}, {pad, pad}, {1, 1}, false};
  if (implicit_stride) attrs.stride.clear();
  auto plan = registry.prepare<Op>(ctx, args, attrs);
  require((plan.provider_id() == "metax.maca.max_pool2d_backward") == !strided,
          "unexpected MaxPool2dBackward provider");
  auto reject = [&](const Context &bad) {
    bool failed = false;
    try {
      plan.validate_execution(bad, args);
    } catch (const std::invalid_argument &) {
      failed = true;
    }
    require(failed && !plan.run_if_supported(bad, args, attrs), "bad rebind submitted");
  };

  mcDevice_t device{};
  mcCtx_t owner{}, other{}, popped{};
  check(mcCtxGetCurrent(&owner));
  check(mcDeviceGet(&device, 0));
  check(mcCtxCreate(&other, 0, device));
  require(owner && other && owner != other, "expected a separate context on the same device");
  {
    Stream foreign;
    Context bad(ctx.device);
    bad.stream = foreign.value;
    reject(bad); // Different current context, even though its stream matches.
    check(mcCtxPopCurrent(&popped));
    require(popped == other, "context restoration");
    require(!registry.can_prepare<Op>(bad, args, attrs), "foreign stream reached a provider");
    reject(bad); // Original context with a foreign stream.
    check(mcCtxPushCurrent(other));
  }
  check(mcCtxPopCurrent(&popped));
  check(mcCtxDestroy(other));
  require(dx.matches(guard), "rejected binding changed output");

  Stream second;
  for (auto stream : {static_cast<mcStream_t>(ctx.stream), second.value}) {
    ctx.stream = stream;
    check(mcMemcpy(dx.storage.get(), guard.data(), dx.bytes, mcMemcpyHostToDevice));
    plan.run(ctx, args);
    check(mcStreamSynchronize(stream));
    auto actual = dx.read();
    for (std::size_t i = 0; i < actual.size(); ++i)
      require((std::isnan(expected[i]) && std::isnan(actual[i])) ||
              std::memcmp(&expected[i], &actual[i], sizeof(float)) == 0, "gradient or padding mismatch");
  }
  std::cout << "PASS " << plan.provider_id() << " kernel=" << k
            << " implicit_stride=" << implicit_stride << std::endl;
}
} // namespace

int main(int argc, char **argv) try {
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "isolate a single MACA device");
  char pci[64]{};
  check(mcDeviceGetPCIBusId(pci, sizeof(pci), 0));
  if (argc == 2) require(std::strcmp(pci, argv[1]) == 0, "wrong physical device");
  std::cout << "visible=" << count << " pci=" << pci << std::endl;
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  Context ctx(Device(Device::Type::kMetax, 0));
  Stream first;
  ctx.stream = first.value;
  for (bool strided : {false, true}) {
    check_streams(ctx, false, strided, false);
    check_streams(ctx, false, strided, true);
    check_streams(ctx, true, strided, false);
  }
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << std::endl;
  return 1;
}
