#include <infini/ops/contracts/safe_softmax.h>
#include <infini/ops/contracts/softmax.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Safe = contracts::SafeSoftmax;
constexpr std::size_t width = 4096;
constexpr auto fp = DataType::kFloat32;

void boundaries(const Context &ctx, sdk::Plan<Safe> &plan, const Safe::Args &a) {
  const auto &registry = sdk::global_registry();
  auto reject = [&](const Context &other) {
    require(!plan.run_if_supported(other, a, {-1}), "wrong stream or context rebound");
    try {
      plan.call(other, a);
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("wrong context executed");
  };
  require(!registry.can_prepare<Safe>(ctx, a, {0}), "wrong axis");
  require(!registry.can_prepare<Safe>(ctx, {a.input, a.input}, {}), "exact alias");
  auto *base = static_cast<float *>(const_cast<void *>(a.input.data()));
  Tensor overlap(base + 1, a.input.shape(), fp, ctx.device);
  require(!registry.can_prepare<Safe>(ctx, {a.input, overlap}, {}), "partial overlap");
  Tensor misaligned(reinterpret_cast<char *>(base) - 1, a.input.shape(), fp, ctx.device);
  require(!plan.run_if_supported(ctx, {misaligned, a.out}, {-1}), "misaligned input rebound");
  Tensor strided(base, {32768, width}, fp, ctx.device, {1, 32768});
  require(!registry.can_prepare<Safe>(ctx, {strided, a.out}, {}), "strided input");
  for (Tensor::Shape shape : {Tensor::Shape{32767, width}, {32768, width - 1}, {1, 32768, width}}) {
    Tensor x(base, shape, fp, ctx.device), out(const_cast<void *>(a.out.data()), shape, fp, ctx.device);
    require(!registry.can_prepare<Safe>(ctx, {x, out}, {}), "other geometry");
  }
  auto other = ctx;
  other.stream = nullptr;
  require(!registry.can_prepare<Safe>(other, a, {}), "implicit stream prepared");
  reject(other);

  mcCtx_t original{}, alternate{};
  check(mcCtxGetCurrent(&original));
  check(mcCtxCreate(&alternate, 0, ctx.device.index()));
  const auto cleanup = [original](auto context) {
    mcCtxDestroy(context);
    mcCtxSetCurrent(original);
  };
  std::unique_ptr<std::remove_pointer_t<mcCtx_t>, decltype(cleanup)> owner(alternate, cleanup);
  Stream stream;
  other.stream = stream.value;
  check(mcCtxSetCurrent(original));
  require(!registry.can_prepare<Safe>(other, a, {}), "foreign stream prepared");
  reject(other);
  check(mcCtxSetCurrent(alternate));
  reject(other);
}

void exercise(const Context &prepare, const Context &run, std::size_t rows) {
  const auto count = rows * width;
  const auto inf = std::numeric_limits<float>::infinity();
  std::vector<float> host(count + 2, 77.f);
  for (std::size_t r = 0; r < rows; ++r) {
    auto *x = host.data() + 1 + r * width;
    const auto kind = r % 16;
    if (kind < 6) {
      std::fill_n(x, width, -inf);
      if (kind == 1) x[0] = std::numeric_limits<float>::quiet_NaN();
      if (kind == 2) x[width - 1] = -std::numeric_limits<float>::quiet_NaN();
      if (kind == 3) x[width / 2] = inf;
      if (kind == 4) x[r % width] = std::numeric_limits<float>::lowest();
      if (kind == 5) x[r % width] = -0.f;
    } else {
      for (std::size_t c = 0; c < width; ++c)
        x[c] = (int((r * 401 + c * 79) % 509) - 254) / 13.f;
      if (kind == 6) x[width - 1] = inf;
      if (kind == 7) x[0] = -inf;
    }
  }
  Buffer input(host);
  std::vector<float> sentinel(count + 2, -37.f);
  Buffer reference(sentinel), result(sentinel);
  auto view = [&](const Buffer &buffer) {
    return Tensor(static_cast<float *>(buffer.storage.get()) + 1, {rows, width}, fp, run.device);
  };
  const auto x = view(input), y = view(reference), z = view(result);
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Safe>(prepare, {x, y}, {-1});
#ifdef METAX_TEST_STAGED_DEFAULT
  require(plan.provider_id() == std::string("metax.maca.safe_softmax.prefer_staged:") + Safe::hash, "wrong default");
#else
  require(plan.provider_id() == std::string("metax.maca.safe_softmax:") + Safe::hash, "wrong provider");
#endif
  require(!plan.workspace_size_in_bytes(), "unexpected workspace");
  require(bool(registry.can_prepare<Safe>(prepare, {x, z}, {1})), "last axis rejected");
  if (rows == 32768) boundaries(prepare, plan, {x, z});
  require(result.matches(sentinel), "rejection modified output");
  require(plan.run_if_supported(run, {x, z}, {-1}), "same-context stream rebind");
  auto ordinary = registry.prepare<contracts::Softmax>(prepare, {x, y}, {-1});
  ordinary.run(run, {x, y});
  check(mcStreamSynchronize(static_cast<mcStream_t>(run.stream)));
  require(input.matches(host), "input changed");
  const auto actual = result.read(), expected = reference.read();
  require(actual.front() == -37.f && actual.back() == -37.f, "guard changed");
  for (std::size_t i = 1; i <= count; ++i) {
    const auto kind = ((i - 1) / width) % 16;
    if (!kind)
      require(actual[i] == 0.f && !std::signbit(actual[i]), "masked row not positive zero");
    else if (kind <= 3 || kind == 6)
      require(std::isnan(actual[i]) && std::isnan(expected[i]), "nonfinite row lost NaN");
    else {
      if (!std::isfinite(actual[i]) || std::memcmp(&actual[i], &expected[i], sizeof(float))) {
        std::cerr << "index " << i - 1 << " kind " << kind << std::hexfloat
                  << " input " << host[i] << " got " << actual[i] << " expected " << expected[i] << '\n';
        throw std::runtime_error("ordinary Softmax bits changed");
      }
      if (kind == 4 || kind == 5)
        require(actual[i] == (host[i] == -inf ? 0.f : 1.f), "single visible value");
    }
  }
  std::cout << "PASS " << rows << "x" << width << " " << plan.provider_id() << '\n';
}
} // namespace

int main() try {
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "expose exactly one MACA device");
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  Stream first, second;
  Context a(Device(Device::Type::kMetax, 0)), b(a.device);
  a.stream = first.value;
  b.stream = second.value;
  exercise(a, b, 32768);
  exercise(b, a, 65536);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
