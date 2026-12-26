#include <infini/ops/contracts/softmax.h>
#include <infini/ops/contracts/softmax_backward.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <iterator>
#include <cmath>
#include <iostream>
#include <type_traits>

// Link the two provider objects into this consumer. A DOMAIN implementation
// must not hide an unintended rejection or satisfy a negative case.
namespace infini::ops::sdk {
void register_hygon_dtk_softmax(Registry &);
void register_hygon_dtk_softmax_backward(Registry &);
} // namespace infini::ops::sdk

// Simulate a foreign owner without acquiring a second physical device.
// All positive cases delegate to the real DTK stream query.
static bool foreign_owner = false;
extern "C" int __real_hipStreamGetDevice(void *, int *);
extern "C" int __wrap_hipStreamGetDevice(void *stream, int *device) {
  const int status = __real_hipStreamGetDevice(stream, device);
  if (foreign_owner && !status) ++*device;
  return status;
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using F = contracts::Softmax;
using B = contracts::SoftmaxBackward;
using BF = infini::rt::BFloat16;

template <class T> T cast(float v) {
  if constexpr (std::is_same_v<T, float>) return v;
  else return BF::FromFloat(v);
}
float real(float x) { return x; }
float real(BF x) { return x.ToFloat(); }

template <class T> struct Storage {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&cudaFree)> ptr{nullptr, cudaFree};
  explicit Storage(std::size_t n) : host(n, cast<T>(-7)) {
    void *p = nullptr;
    checked(cudaMalloc(&p, n * sizeof(T)));
    ptr.reset(p);
  }
  T *data() { return static_cast<T *>(ptr.get()); }
  void upload(cudaStream_t s) {
    checked(cudaMemcpyAsync(data(), host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, s));
  }
  void read() {
    checked(cudaMemcpy(host.data(), data(), host.size() * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

template <class T> void check(T actual, double expected, const char *op) {
  const auto value = real(actual);
  const double tol = sizeof(T) == 2 ? 0.004 : 3e-6;
  require(std::isnan(expected) ? std::isnan(value)
                               : std::abs(value - expected) <= 1e-9 + tol * std::abs(expected), op);
}

template <class T>
void exercise(const sdk::Registry &registry, Device device, std::size_t width, bool padded) {
  constexpr std::size_t rows = 9;
  const std::size_t pitch = width + (padded ? 3 : 0);
  const std::size_t span = pitch * rows + 16;
  const auto dtype = sizeof(T) == 2 ? DataType::kBFloat16 : DataType::kFloat32;
  Storage<T> x(2 * span), dy(2 * span), y(2 * span), dx(2 * span);
  auto view = [&](Storage<T> &b, std::size_t off) {
    return Tensor(b.data() + off, {rows, width}, dtype, device,
                  {static_cast<Tensor::Stride>(pitch), 1});
  };
  Stream streams[2];
  Context ctx(device);
  ctx.stream = streams[0].handle;
  auto f = registry.prepare<F>(ctx, {view(x, 0), view(y, 0)}, {-1});
  if (padded)
    require(!registry.can_prepare<B>(ctx, {view(dy, 0), view(y, 0), view(dx, 0)}, {1}),
            "unexpected backward padded layout");
  std::unique_ptr<sdk::Plan<B>> b;
  if (!padded)
    b = std::make_unique<sdk::Plan<B>>(
        registry.prepare<B>(ctx, {view(dy, 0), view(y, 0), view(dx, 0)}, {1}));
  if (width) {
    require(!f.run_if_supported(ctx, {view(x, 0), view(x, 1)}, {-1}), "forward partial alias");
    require(!f.run_if_supported(ctx, {view(x, 0), view(x, 0)}, {-1}), "forward exact alias");
    const Tensor repeated(x.data(), {rows, width}, dtype, device, {0, 1});
    require(!f.run_if_supported(ctx, {repeated, view(y, 0)}, {-1}), "forward changed strides");
  }
  require(!registry.can_prepare<F>(ctx, {view(x, 0), view(y, 0)}, {-3}), "invalid axis");
  if (b && width) {
    require(!registry.can_prepare<B>(ctx, {view(dy, 0), view(y, 0), view(dx, 0)}, {0}),
            "non-last backward axis");
    require(!b->run_if_supported(ctx, {view(dy, 0), view(y, 0), view(dy, 1)}, {1}),
            "backward partial alias");
    require(!b->run_if_supported(ctx, {view(dy, 0), view(y, 0), view(y, 0)}, {1}),
            "backward saved output alias");
  }

  // The second binding is shifted by one element and uses a different stream.
  const std::size_t offsets[] = {0, span + 1};
  for (auto off : offsets) {
    for (std::size_t r = 0; r < rows; ++r) {
      for (std::size_t j = 0; j < width; ++j) {
        const auto k = off + r * pitch + j;
        float v = float((j * 31 + off) % 197) / 19.f - 5;
        if (r == 1 && j % 3) v = -INFINITY;
        if (r == 2) v = -INFINITY; // raw softmax: NaN, safe masking belongs to its caller
        if (r == 3) v = j + 1 == width ? 1e30f : -1e30f;
        if (r == 4 && j == 0) v = INFINITY;
        if (r == 5 && j + 1 == width) v = NAN;
        if (r == 6) v = -1e30f;
        if (r == 7) v = j == 0 ? 0.f : -85.f;
        if (r == 8) v = j + 1 == width ? -8.f : -INFINITY;
        x.host[k] = cast<T>(v);
        dy.host[k] = cast<T>(float((j * 19 + off) % 101) / 32.f - 1.5f);
      }
    }
  }
  for (auto *p : {&x, &dy, &y, &dx}) p->upload(streams[0].handle);
  checked(cudaStreamSynchronize(streams[0].handle));
  cudaEvent_t ready;
  checked(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
  for (int i = 0; i < 2; ++i) {
    const auto off = offsets[i];
    ctx.stream = streams[i].handle;
    if (i) checked(cudaStreamWaitEvent(streams[i].handle, ready, 0));
    f.run(ctx, {view(x, off), view(y, off)});
    if (b) b->run(ctx, {view(dy, off), view(y, off), view(dx, off)});
    if (!i) checked(cudaEventRecord(ready, streams[i].handle));
  }
  checked(cudaStreamSynchronize(streams[1].handle));
  checked(cudaEventDestroy(ready));
  y.read();
  dx.read();
  for (auto off : offsets) {
    for (std::size_t r = 0; r < rows; ++r) {
      const auto start = off + r * pitch;
      double peak = -INFINITY, sum = 0, dot = 0;
      for (auto j = start; j < start + width; ++j)
        peak = std::max(peak, double(real(x.host[j])));
      for (auto j = start; j < start + width; ++j) {
        sum += std::exp(real(x.host[j]) - peak);
        dot += double(real(y.host[j])) * real(dy.host[j]);
      }
      for (auto j = start; j < start + width; ++j) {
        check(y.host[j], std::exp(real(x.host[j]) - peak) / sum, "forward reference");
        if (b) check(dx.host[j], real(y.host[j]) * (real(dy.host[j]) - dot), "backward reference");
      }
      if (padded || r + 1 == rows)
        require(real(y.host[start + width]) == -7 && real(dx.host[start + width]) == -7,
                "guard overwritten");
    }
  }
}
// Retain the plans across ordered stream switches. Change only one address
// at each transition, with different payloads and one-element misalignment.
template <class T>
void cancellation(const sdk::Registry &registry, Device device) {
  constexpr std::size_t n = 4096, shift = n + 1;
  constexpr auto type = sizeof(T) == 2 ? DataType::kBFloat16 : DataType::kFloat32;
  Storage<T> x(2 * shift), dy(2 * shift), y(2 * shift), dx(2 * shift);
  std::fill(x.host.begin(), x.host.end(), cast<T>(-INFINITY));
  std::fill(dy.host.begin(), dy.host.end(), cast<T>(0));
  for (auto i : {0, 1, 256, 512}) x.host[i] = cast<T>(0);
  x.host[shift] = x.host[shift + 1] = cast<T>(0);
  dy.host[0] = cast<T>(8);
  dy.host[256] = cast<T>(-8);
  dy.host[512] = cast<T>(0x1p-21f);
  dy.host[shift + 1] = cast<T>(2);

  auto tensor = [&](Storage<T> &buf, std::size_t off) {
    return Tensor(buf.data() + off, {1, n}, type, device);
  };
  Stream streams[2];
  Context ctx(device);
  ctx.stream = streams[0].handle;
  const F::Args fa{tensor(x, 0), tensor(y, 0)};
  const B::Args ba{tensor(dy, 0), tensor(y, 0), tensor(dx, 0)};
  auto f = registry.prepare<F>(ctx, fa, {-1});
  auto b = registry.prepare<B>(ctx, ba, {-1});
  auto rejects = [&](const Context &c) {
    return !registry.can_prepare<F>(c, fa, {-1}) && !registry.can_prepare<B>(c, ba, {-1}) &&
           !f.run_if_supported(c, fa, {-1}) && !b.run_if_supported(c, ba, {-1});
  };
  const Context default_stream(device);
  require(registry.can_prepare<F>(default_stream, fa, {-1}) &&
          !registry.can_prepare<B>(default_stream, ba, {-1}) &&
          !b.run_if_supported(default_stream, ba, {-1}), "unexpected default stream policy");
  foreign_owner = true;
  require(rejects(ctx), "accepted a stream from another device");
  foreign_owner = false;

  struct Binding { std::size_t x, y, dy, dx; };
  const Binding bindings[] = {
      {0, 0, 0, 0}, {shift, 0, 0, 0}, {shift, shift, 0, 0}, {0, shift, 0, 0},
      {0, shift, shift, 0}, {0, shift, shift, shift}, {0, 0, shift, shift},
      {0, 0, 0, shift}, {0, 0, 0, 0}};
  // Take device-side snapshots before the next binding can overwrite them.
  Storage<T> saved(2 * n * std::size(bindings));
  for (auto *buf : {&x, &dy, &y, &dx}) buf->upload(streams[0].handle);
  checked(cudaStreamSynchronize(streams[0].handle));
  require(f.run_if_supported(default_stream, fa, {-1}), "forward rejected default stream rebind");
  checked(cudaStreamSynchronize(nullptr));
  cudaEvent_t done;
  checked(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
  for (std::size_t i = 0; i < std::size(bindings); ++i) {
    auto stream = streams[i % 2].handle;
    if (i) checked(cudaStreamWaitEvent(stream, done, 0));
    ctx.stream = stream;
    const auto &a = bindings[i];
    checked(cudaMemsetAsync(y.data() + a.y, 0xff, n * sizeof(T), stream));
    checked(cudaMemsetAsync(dx.data() + a.dx, 0xff, n * sizeof(T), stream));
    f.run(ctx, {tensor(x, a.x), tensor(y, a.y)});
    b.run(ctx, {tensor(dy, a.dy), tensor(y, a.y), tensor(dx, a.dx)});
    auto *dst = saved.data() + 2 * n * i;
    checked(cudaMemcpyAsync(dst, y.data() + a.y, n * sizeof(T), cudaMemcpyDeviceToDevice, stream));
    checked(cudaMemcpyAsync(dst + n, dx.data() + a.dx, n * sizeof(T), cudaMemcpyDeviceToDevice, stream));
    checked(cudaEventRecord(done, stream));
  }
  checked(cudaEventSynchronize(done));
  checked(cudaEventDestroy(done));
  saved.read();
  for (std::size_t i = 0; i < std::size(bindings); ++i) {
    const auto &a = bindings[i];
    const auto *p = saved.host.data() + 2 * n * i;
    const double dot = a.dy ? 0.5 : (a.x ? 4.0 : 0x1p-23);
    for (std::size_t j = 0; j < n; ++j) {
      const double prob = std::isfinite(real(x.host[a.x + j])) ? (a.x ? 0.5 : 0.25) : 0;
      const auto grad = cast<T>(float(prob * (real(dy.host[a.dy + j]) - dot)));
      require(real(p[j]) == prob, "stale softmax binding");
      require(real(p[n + j]) == real(grad), "lost residual or stale gradient binding");
    }
    if (!a.x && !a.dy)
      require(real(p[n + 1]) == -0x1p-25f, "softmax cancellation");
  }
  std::cout << (sizeof(T) == 2 ? "BF16" : "FP32")
            << " cancellation, nine ordered bindings and stream rejection passed\n";
}

// Exercise both sides of the 65535-row grid limit. Keep the host footprint
// bounded and inspect all rows, including the last valid row of an odd grid.
void long_attention(const sdk::Registry &registry, Device device) {
  constexpr std::size_t width = 4096, rows = 65537, period = 8;
  constexpr auto count = width * rows;
  constexpr auto chunk = 256 * width;
  static_assert(chunk % (width * period) == 0);
  std::vector<float> pattern(period * width, -INFINITY);
  // Row 0 is fully masked. Rows 1 and 2 must propagate NaN, even with
  // a subsequent finite score or with every other score masked.
  pattern[width] = NAN;
  pattern[2 * width - 1] = 0;
  pattern[3 * width - 1] = NAN;
  pattern[3 * width] = INFINITY;
  pattern[5 * width - 1] = -FLT_MAX;
  std::fill_n(pattern.data() + 5 * width, width, -FLT_MAX);
  // All contributions belong to lane 0. Each exp(-18) is below half an
  // ulp at 1, but combining them first would change the leading probability.
  pattern[6 * width] = 0;
  for (auto j = 256u; j < width; j += 256) pattern[6 * width + j] = -18.f;
  pattern[7 * width + 255] = pattern[8 * width - 1] = 0;

  auto allocate = [=] {
    void *p = nullptr;
    checked(cudaMalloc(&p, (count + 2) * sizeof(float)));
    return std::unique_ptr<float, decltype(&cudaFree)>(static_cast<float *>(p), cudaFree);
  };
  auto x = allocate(), y = allocate();
  Stream streams[2];
  Context ctx(device);
  auto tensor = [&](float *p, std::size_t n) {
    return Tensor(p, {n, width}, DataType::kFloat32, device);
  };
  const auto bytes = (count + 2) * sizeof(float);
  checked(cudaMemset(x.get(), 0x55, bytes));
  checked(cudaMemset(y.get(), 0x55, bytes));
  checked(cudaMemcpy(x.get() + 1, pattern.data(), pattern.size() * sizeof(float),
                     cudaMemcpyHostToDevice));
  for (auto n = pattern.size(); n < count; n *= 2)
    checked(cudaMemcpy(x.get() + 1 + n, x.get() + 1, std::min(n, count - n) * sizeof(float),
                       cudaMemcpyDeviceToDevice));
  checked(cudaDeviceSynchronize());

  for (const auto n : {rows - 2, rows - 1, rows}) {
    ctx.stream = streams[0].handle;
    auto plan = registry.prepare<F>(ctx, {tensor(x.get(), n), tensor(y.get(), n)}, {-1});
    const F::Args args{tensor(x.get() + 1, n), tensor(y.get() + 1, n)};
    ctx.stream = streams[1].handle;
    require(!plan.run_if_supported(ctx, {args.input, tensor(x.get() + 2, n)}, {-1}),
            "large partial overlap accepted");
    checked(cudaMemsetAsync(y.get(), 0x55, bytes, streams[1].handle));
    plan.run(ctx, args);
    checked(cudaStreamSynchronize(streams[1].handle));

    std::vector<float> actual(chunk), expected(chunk);
    for (std::size_t j = 0; j < chunk; ++j) expected[j] = pattern[j % pattern.size()];
    for (std::size_t i = 0; i < count; i += chunk) {
      const auto len = std::min(chunk, count - i);
      checked(cudaMemcpy(actual.data(), x.get() + 1 + i, len * sizeof(float), cudaMemcpyDeviceToHost));
      require(!std::memcmp(actual.data(), expected.data(), len * sizeof(float)), "modified scores");
      checked(cudaMemcpy(actual.data(), y.get() + 1 + i, len * sizeof(float), cudaMemcpyDeviceToHost));
      const auto valid = std::min(i + len, n * width) - std::min(i, n * width);
      if (valid < len) {
        const auto *tail = reinterpret_cast<const unsigned char *>(actual.data() + valid);
        require(std::all_of(tail, tail + (len - valid) * sizeof(float),
                            [](unsigned char byte) { return byte == 0x55; }),
                "wrote beyond attention rows");
      }
      for (std::size_t j = 0; j < valid; ++j) {
        const auto row = ((i + j) / width) % period;
        const float v = actual[j];
        if (row < 4) {
          require(std::isnan(v), "nonfinite attention row");
        } else if (expected[j] == -INFINITY) {
          require(v == 0 && !std::signbit(v), "masked score");
        } else if (row == 6 && j % width) {
          check(v, std::exp(-18.0), "small attention probability");
        } else {
          require(v == (row == 5 ? 1.f / width : row == 7 ? 0.5f : 1.f),
                  "attention peak or ordered sum");
        }
      }
    }
    for (auto p : {x.get(), y.get()}) {
      for (auto q : {p, p + count + 1}) {
        unsigned guard;
        checked(cudaMemcpy(&guard, q, sizeof(guard), cudaMemcpyDeviceToHost));
        require(guard == 0x55555555u, "attention guard overwritten");
      }
    }
    std::cout << "FP32 attention " << n << " rows passed\n";
  }
}
} // namespace

int main() {
  try {
    checked(cudaSetDevice(0));
    const Device device(Device::Type::kHygon, 0);
    sdk::Registry registry;
    sdk::register_hygon_dtk_softmax(registry);
    sdk::register_hygon_dtk_softmax_backward(registry);
    registry.freeze();
    long_attention(registry, device);
    cancellation<float>(registry, device);
    cancellation<BF>(registry, device);
    for (auto width : {4096, 4095, 4097, 1, 0}) {
      exercise<float>(registry, device, width, false);
      exercise<BF>(registry, device, width, false);
    }
    exercise<float>(registry, device, 4096, true);
    exercise<BF>(registry, device, 4096, true);
    std::cout << "HYGON_SOFTMAX_PASSED\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
