#include <infini/ops/contracts/add.h>
#include <infini/ops/local_providers.h>
#include "../../metax_device_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Add = contracts::Add;

unsigned launches = 0;
unsigned threads = 0;
bool invalidate = false;
mcError_t status = mcSuccess;
} // namespace

// Observe local submissions only. Exercise a real MACA launch failure without
// changing the provider, and distinguish packed and scalar launches by size.
extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args,
                                           size_t bytes, mcStream_t stream) {
  ++launches;
  threads = grid.x * block.x;
  if (invalidate) block.x = 0;
  status = __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
  return status;
}

namespace {
template <class T> T store(float x) {
  if constexpr (sizeof(T) == 4) return x;
  if (std::isnan(x)) return 0x7fc0;
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(x));
  return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
}

template <class T> float load(T x) {
  if constexpr (sizeof(T) == 4) return x;
  const std::uint32_t bits = std::uint32_t(x) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

template <class T> struct Array {
  std::vector<T> host;
  T *ptr = nullptr;
  explicit Array(std::size_t n) : host(n + 32, store<T>(-17.f)) {
    check(mcMalloc(reinterpret_cast<void **>(&ptr), host.size() * sizeof(T)));
  }
  Array(const Array &) = delete;
  ~Array() { mcFree(ptr); }
  void upload() { check(mcMemcpy(ptr, host.data(), host.size() * sizeof(T), mcMemcpyHostToDevice)); }
  void verify(bool output = false) const {
    auto actual = host;
    check(mcMemcpy(actual.data(), ptr, host.size() * sizeof(T), mcMemcpyDeviceToHost));
    for (std::size_t i = 0; i < host.size(); ++i) {
      if (!std::memcmp(&actual[i], &host[i], sizeof(T))) continue;
      if (output && std::isnan(load(actual[i])) && std::isnan(load(host[i]))) continue;
      std::cerr << "index " << i << " expected " << std::hexfloat << load(host[i])
                << " actual " << load(actual[i]) << '\n';
      throw std::runtime_error("storage mismatch");
    }
  }
};

enum class Layout { Dense, Left, Right, Padded, Column };

template <class T>
void exercise(const sdk::Registry &reg, Context ctx, Layout layout, std::size_t rows,
              std::size_t width, double alpha, bool packed) {
  const auto pitch = width + (layout == Layout::Padded);
  const auto n = rows * pitch;
  const auto type = sizeof(T) == 2 ? DataType::kBFloat16 : DataType::kFloat32;
  const bool left = layout == Layout::Left, right = layout == Layout::Right;
  const bool column = layout == Layout::Column;
  Array<T> x(n), y(n), z(n);
  using F = std::numeric_limits<float>;
  const float special[] = {0, -0.f, F::infinity(), -F::infinity(), F::quiet_NaN(), 0x1.fep127f,
                           0x1p-133f, 0x1p-126f, -1, 1, 0x1p-8f, 0x1.02p0f};
  for (std::size_t i = 0; i < n + 1; ++i) {
    x.host[16 + i] = store<T>(i % 43 < 12 ? special[i % 43] : float(int(i % 73) - 37) / 13);
    y.host[16 + i] = store<T>(i % 37 < 12 ? special[i % 37] : float(int(i % 31) - 17) / 7);
  }
  x.upload();
  y.upload();
  auto full = [&](T *data) {
    return Tensor(data, {1, rows, width}, type, ctx.device,
                  {long(n), long(pitch), 1});
  };
  auto lhs = [&](unsigned offset) {
    auto *p = x.ptr + 16 + offset;
    return left ? Tensor(p, {1, 1, width}, type, ctx.device, {0, 0, 1}) : full(p);
  };
  auto rhs = [&](unsigned offset) {
    auto *p = y.ptr + 16 + offset;
    if (column) return Tensor(p, {rows, 1}, type, ctx.device, {1, 1});
    return right ? Tensor(p, {width}, type, ctx.device, {1}) : full(p);
  };
  auto a = lhs(0), b = rhs(0), out = full(z.ptr + 16);
  const Add::Attrs attrs{alpha};
  auto plan = reg.prepare<Add>(ctx, {a, b, out}, attrs);
  require(plan.provider_id() == std::string("pilot.metax.add.0:") + Add::hash &&
          !plan.workspace_size_in_bytes() && !plan.capture_safe(), "plan");
  launches = 0;
  require(!plan.run_if_supported(ctx, {a, b, out}, {alpha == 0 ? -alpha : 0.}), "alpha changed");
  for (auto *ptr : {x.ptr + 16, y.ptr + 16, x.ptr + 17}) {
    auto alias = full(ptr);
    require(!reg.can_prepare<Add>(ctx, {a, b, alias}, attrs) &&
            !plan.run_if_supported(ctx, {a, b, alias}, attrs), "alias accepted");
  }
  require(!launches, "invalid call launched");
  const float scale = load(store<T>(float(alpha)));
  Stream second;
  auto first = ctx.stream;
  for (int k : {0, 1, 2, 3, 4}) {
    const int dx = k == 1, dy = k == 2, dz = k == 3;
    ctx.stream = k % 2 ? second.value : first;
    auto u = lhs(dx), v = rhs(dy), w = full(z.ptr + 16 + dz);
    std::fill(z.host.begin(), z.host.end(), store<T>(-17.f));
    z.upload();
    launches = 0;
    plan.call(ctx, {u, v, w});
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(launches == 1 && status == mcSuccess, "submission");
    require((threads < rows * width) == (packed && (k == 0 || k == 4)), "unexpected launch size");
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t j = 0; j < width; ++j) {
        const auto i = r * pitch + j;
        const double f = load(x.host[16 + dx + (left ? j : i)]);
        const double g = load(y.host[16 + dy + (right ? j : column ? r : i)]);
        // The MACA BF16 Add expression contracts in FP32. The FP32
        // provider explicitly rounds the product before the sum.
        if constexpr (sizeof(T) == 2)
          z.host[16 + dz + i] = store<T>(std::fma(scale, float(g), float(f)));
        else
          z.host[16 + dz + i] = float(f + double(float(double(scale) * g)));
      }
    }
    z.verify(true);
    x.verify();
    y.verify();
  }
  std::cout << "PASS bytes=" << sizeof(T) << " rows=" << rows << " width=" << width
            << " layout=" << int(layout) << " alpha=" << alpha << " packed=" << packed
            << " threads=" << threads << std::endl;
}

void invalid_bindings(const sdk::Registry &reg, const Context &ctx) {
  Array<float> x(4096), z(4096);
  x.upload();
  z.upload();
  Tensor a(x.ptr, {4096}, DataType::kFloat32, ctx.device, {1});
  Tensor b(x.ptr, {4095}, DataType::kFloat32, ctx.device, {1});
  Tensor out(z.ptr, {4096}, DataType::kFloat32, ctx.device, {1});
  Tensor overlap(z.ptr, {4096}, DataType::kFloat32, ctx.device, {0});
  Tensor mixed(x.ptr, {4096}, DataType::kBFloat16, ctx.device, {1});
  Tensor empty(x.ptr, {0}, DataType::kFloat32, ctx.device, {1});
  launches = 0;
  require(!reg.can_prepare<Add>(ctx, {a, b, out}, {}) &&
          !reg.can_prepare<Add>(ctx, {a, a, overlap}, {}) &&
          !reg.can_prepare<Add>(ctx, {a, mixed, out}, {}), "invalid tensors accepted");
  reg.prepare<Add>(ctx, {empty, empty, empty}, {}).call(ctx, {empty, empty, empty});
  Add::Args args{a, a, out};
  auto plan = reg.prepare<Add>(ctx, args, {});
  mcCtx_t active{}, other{}, popped{}, owner{};
  check(mcCtxGetCurrent(&active));
  mcDevice_t device;
  check(mcDeviceGet(&device, 0));
  check(mcCtxCreate(&other, 0, device));
  mcStream_t stream{};
  check(mcStreamCreateWithFlags(&stream, mcStreamNonBlocking));
  check(mcCtxPopCurrent(&popped));
  check(mcStreamGetCtx(stream, &owner));
  require(active && active != other && popped == other && owner == other, "context setup");
  auto foreign = ctx;
  foreign.stream = stream;
  require(!reg.can_prepare<Add>(foreign, args, {}) &&
          !plan.run_if_supported(foreign, args, {}), "foreign stream accepted");
  check(mcCtxPushCurrent(other));
  check(mcStreamDestroy(stream));
  check(mcCtxPopCurrent(&popped));
  check(mcCtxDestroy(other));
  require(!launches, "invalid or empty submission");
  for (unsigned offset : {0, 1}) {
    Tensor u(x.ptr + offset, {4096}, DataType::kFloat32, ctx.device, {1});
    launches = 0;
    invalidate = true;
    bool threw = false;
    try {
      plan.run_if_supported(ctx, {u, a, out}, {});
    } catch (const std::runtime_error &) {
      threw = true;
    }
    invalidate = false;
    const auto pending = mcGetLastError();
    require(threw && launches == 1 && status != mcSuccess && pending == status, "launch error lost");
    std::cout << "PASS rejected launch offset=" << offset << " MACA=" << int(status) << std::endl;
    z.verify();
  }
  auto normal = ctx;
  normal.stream = nullptr;
  plan.call(normal, args);
  check(mcStreamSynchronize(nullptr));
  std::fill_n(z.host.begin(), 4096, -34.f);
  z.verify();
  std::cout << "PASS invalid metadata, empty, foreign stream, default stream recovery\n";
}

template <class T> void run(const sdk::Registry &reg, const Context &ctx) {
  for (auto layout : {Layout::Dense, Layout::Left, Layout::Right})
    for (double alpha : {1., -0.3, -0., 0.5, -2.})
      exercise<T>(reg, ctx, layout, 9, 1024, alpha, true);
  exercise<T>(reg, ctx, Layout::Dense, 1, 2047, 1., false);
  exercise<T>(reg, ctx, Layout::Dense, 1, 2048, 1., true);
  exercise<T>(reg, ctx, Layout::Dense, 1, 2049, 1., false);
  exercise<T>(reg, ctx, Layout::Right, 8, 1025, -0.3, false);
  exercise<T>(reg, ctx, Layout::Column, 32, 128, -2., false);
  exercise<T>(reg, ctx, Layout::Padded, 7, 1152, 1., false);
}
} // namespace

int main() {
  try {
    int count = 0;
    check(mcGetDeviceCount(&count));
    require(count == 1, "isolate one device");
    check(mcSetDevice(0));
    Context ctx(Device(Device::Type::kMetax, 0));
    infini::rt::set_runtime_device_type(ctx.device.type());
    Stream first;
    ctx.stream = first.value;
    sdk::Registry reg;
    sdk::register_local_providers(reg);
    reg.freeze();
    run<std::uint16_t>(reg, ctx);
    run<float>(reg, ctx);
    invalid_bindings(reg, ctx);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
