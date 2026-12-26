#include <infini/ops/contracts/mul.h>
#include <infini/ops/local_providers.h>
#include <mcr/mc_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using Mul = contracts::Mul;
using Shape = Tensor::Shape;
using Strides = Tensor::Strides;

void require(bool ok, const std::string &message) {
  if (!ok) throw std::runtime_error(message);
}

void check(mcError_t status) {
  if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
}

struct Stream {
  mcStream_t value{};
  Stream() { check(mcStreamCreateWithFlags(&value, mcStreamNonBlocking)); }
  ~Stream() { mcStreamDestroy(value); }
};

struct Buffer {
  void *data{};
  explicit Buffer(std::size_t bytes) { check(mcMalloc(&data, bytes)); }
  Buffer(const Buffer &) = delete;
  ~Buffer() { mcFree(data); }
};

using Half = infini::rt::Float16;
template <class T>
constexpr DataType dtype = std::is_same_v<T, Half> ? DataType::kFloat16
                         : sizeof(T) == 4 ? DataType::kFloat32 : DataType::kBFloat16;

// Round an FP32 product to nearest-even without using a device conversion.
template <class T> T encode(float value) {
  if constexpr (sizeof(T) == 4) return value;
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if (std::isnan(value)) return 0x7fc0;
  return static_cast<T>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

template <> Half encode(float value) { return Half::FromFloat(value); }

template <class T> float decode(T value) {
  if constexpr (sizeof(T) == 4) return value;
  const std::uint32_t bits = std::uint32_t(value) << 16;
  float result;
  std::memcpy(&result, &bits, sizeof(bits));
  return result;
}

template <> float decode(Half value) { return value.ToFloat(); }

struct View {
  Shape shape;
  Strides strides;
  std::size_t span = 1;

  View(Shape s, Strides st = {}) : shape(s), strides(st) {
    if (strides.empty()) {
      strides.resize(s.size());
      for (std::size_t i = s.size(); i-- > 0;)
        strides[i] = i + 1 == s.size() ? 1 : strides[i + 1] * s[i + 1];
    }
    for (std::size_t i = 0; i < s.size(); ++i)
      if (s[i]) span += (s[i] - 1) * strides[i];
  }

  std::size_t index(std::size_t linear, const Shape &out) const {
    std::size_t offset = 0;
    for (std::size_t i = shape.size(); i-- > 0;) {
      const auto extent = out[out.size() - shape.size() + i];
      if (shape[i] > 1) offset += (linear % extent) * strides[i];
      linear /= extent;
    }
    return offset;
  }
};

template <class T> struct Storage {
  View view;
  std::vector<T> host;
  Buffer gpu;
  unsigned start;
  Storage(View v, unsigned shift, int seed)
      : view(v), host(v.span + 32, encode<T>(-73)), gpu(host.size() * sizeof(T)), start(16 + shift) {
    using F = std::numeric_limits<float>;
    const float special[] = {0, -0.f, F::infinity(), -F::infinity(), F::quiet_NaN(),
                             0x1.fep127f, F::min(), 0x1p-133f, -1, 1, 0.5f, 2,
                             65504.f, 0x1p-14f, 0x1p-24f, 1.0009765625f};
    if (seed)
      for (std::size_t i = 0; i < v.span; ++i) {
        const auto j = (i + seed) % 41;
        host[start + i] = encode<T>(j < 16 ? special[j] : float(int(i * seed % 193) - 96) / 17);
      }
    check(mcMemcpy(gpu.data, host.data(), host.size() * sizeof(T), mcMemcpyHostToDevice));
  }
  Tensor tensor(Device device) const {
    return Tensor(static_cast<T *>(gpu.data) + start, view.shape,
                  dtype<T>, device, view.strides);
  }
  void verify(const std::string &name) const {
    auto result = host;
    check(mcMemcpy(result.data(), gpu.data, result.size() * sizeof(T), mcMemcpyDeviceToHost));
    for (std::size_t i = 0; i < host.size(); ++i) {
      if (!std::memcmp(&result[i], &host[i], sizeof(T))) continue;
      if (std::isnan(decode(result[i])) && std::isnan(decode(host[i]))) continue;
      std::cerr << name << " bytes=" << sizeof(T) << " index=" << i << " actual="
                << std::hexfloat << decode(result[i]) << " expected=" << decode(host[i]) << '\n';
      throw std::runtime_error("incorrect storage");
    }
  }
};

template <class T> struct Case {
  Storage<T> x, y, z;
  Mul::Args args;
  Case(Device d, View a, View b, View out, unsigned shift)
      : x(a, shift & 1, 13 + shift), y(b, (shift >> 1) & 1, 11 + shift),
        z(out, shift != 0, 0), args{x.tensor(d), y.tensor(d), z.tensor(d)} {
    for (std::size_t i = 0; i < args.out.numel(); ++i) {
      const auto lhs = decode(x.host[x.start + a.index(i, out.shape)]);
      const auto rhs = decode(y.host[y.start + b.index(i, out.shape)]);
      z.host[z.start + out.index(i, out.shape)] = encode<T>(lhs * rhs);
    }
  }
  void verify(const std::string &name) const {
    x.verify(name + "/input");
    y.verify(name + "/other");
    z.verify(name + "/out");
  }
};

// Equal input addresses are a property of this call, not the prepared plan.
// A shared base address alone also does not imply equal views.
void test_square_rebind(const sdk::Registry &r, const Context &ctx) {
  Stream other;
  auto next = ctx;
  next.stream = other.value;
  for (const View &shape : {View({2047}), View({2048}), View({2051}), View({1, 407, 2560}),
                            View({1, 8, 407, 256}, {833536, 256, 2048, 1})}) {
    const View out(shape.shape);
    Storage<float> x(shape, 0, 13), y(shape, 0, 11), offset(shape, 1, 7);
    Storage<float> square(out, 0, 0), product(out, 0, 0), shifted(out, 1, 0);
    for (std::size_t i = 0; i < out.span; ++i) {
      const auto j = shape.index(i, out.shape);
      const float a = x.host[x.start + j], b = offset.host[offset.start + j];
      square.host[square.start + i] = a * a;
      product.host[product.start + i] = a * y.host[y.start + j];
      shifted.host[shifted.start + i] = b * b;
    }
    const auto a = x.tensor(ctx.device), b = y.tensor(ctx.device), c = offset.tensor(ctx.device);
    const Mul::Args same{a, a, square.tensor(ctx.device)};
    const Mul::Args different{a, b, product.tensor(ctx.device)};
    const Mul::Args unaligned{c, c, shifted.tensor(ctx.device)};
    auto plan = r.prepare<Mul>(ctx, same, {});
    require(!plan.run_if_supported(ctx, {a, a, a}, {}), "square accepted output alias");
    plan.run(ctx, same);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    square.verify("square");
    require(plan.run_if_supported(next, different, {}), "different input rebind");
    plan.run(next, unaligned);
    check(mcStreamSynchronize(other.value));
    product.verify("distinct product");
    shifted.verify("unaligned square");
    check(mcMemsetAsync(static_cast<float *>(square.gpu.data) + square.start, 0,
                        out.span * sizeof(float), static_cast<mcStream_t>(ctx.stream)));
    plan.run(ctx, same);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    square.verify("restored square");
    x.verify("square input");
    y.verify("second input");
    offset.verify("shifted input");
  }

  View shape({16, 256});
  Storage<float> x(shape, 0, 3), z(shape, 0, 0);
  for (unsigned i = 0; i < shape.span; ++i)
    z.host[z.start + i] = x.host[x.start + i] * x.host[x.start + i % 256];
  const auto a = x.tensor(ctx.device);
  Tensor row(static_cast<float *>(x.gpu.data) + x.start, shape.shape, DataType::kFloat32,
             ctx.device, {0, 1});
  Mul::Args args{a, row, z.tensor(ctx.device)};
  r.prepare<Mul>(ctx, args, {}).run(ctx, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  x.verify("shared base");
  z.verify("shared base broadcast");
}

template <class T> void run(const sdk::Registry &r, const Context &ctx) {
  Stream second_stream;
  auto next = ctx;
  next.stream = second_stream.value;
  auto test = [&](const std::string &name, View a, View b, View out) {
    Case<T> first(ctx.device, a, b, out, 0), second(ctx.device, a, b, out, 1),
        third(ctx.device, a, b, out, 2);
    auto plan = r.prepare<Mul>(ctx, first.args, {});
    require(plan.provider_id() == std::string("pilot.metax.mul.0:") + Mul::hash, "wrong provider");
    plan.run(ctx, first.args);
    plan.run(ctx, second.args);
    // A plan may move to a new stream only after ordering its earlier work.
    mcEvent_t ready{};
    check(mcEventCreate(&ready));
    check(mcEventRecord(ready, static_cast<mcStream_t>(ctx.stream)));
    check(mcStreamWaitEvent(second_stream.value, ready, 0));
    require(plan.run_if_supported(next, third.args, {}), "ordered stream rebind rejected");
    check(mcStreamSynchronize(second_stream.value));
    check(mcEventDestroy(ready));
    first.verify(name);
    second.verify(name + "/rebind-x");
    third.verify(name + "/rebind-y");
  };
  for (unsigned n : {1, 3, 4, 7, 8, 9, 15, 16, 17, 257, 2049, 65539}) {
    const View flat({n});
    test("dense-" + std::to_string(n), flat, flat, flat);
    test("scalar-left", View({}), flat, flat);
    test("scalar-right", flat, View({1}), flat);
  }
  const View heads({1, 8, 37, 256}), transposed({1, 8, 37, 256}, {75776, 256, 2048, 1});
  test("projection", transposed, View({1, 1, 37, 256}), heads);
  test("projection-left", View({1, 1, 37, 256}), transposed, heads);
  test("head-norm", transposed, View({1, 8, 37, 1}), heads);
  test("both-strided", transposed, transposed, heads);
  test("padded-width", View({31, 1152}, {1160, 1}), View({1152}), View({31, 1152}));
  test("unaligned-pitch", View({31, 1152}, {1153, 1}), View({1152}), View({31, 1152}));
  test("expanded-row", View({16, 256}, {0, 1}), View({16, 256}), View({16, 256}));
  test("expanded-col", View({16, 256}, {1, 0}), View({16, 256}), View({16, 256}));
  test("two-way-packed", View({8, 1, 256}), View({1, 19, 1}), View({8, 19, 256}));
  test("strided-out", heads, View({256}), transposed);
  test("odd-fallback", View({13, 257}), View({257}), View({13, 257}));
  test("rank-zero", View({}), View({}), View({}));
  test("empty", View({0, 8}), View({8}), View({0, 8}));
  test("row", View({3, 5, 128}), View({128}), View({3, 5, 128}));
  test("group", View({3, 5, 1}), View({3, 5, 128}), View({3, 5, 128}));
  test("odd-row", View({17}), View({33, 17}), View({33, 17}));
  test("odd-group", View({37, 13}), View({37, 1}), View({37, 13}));
  test("two-way", View({3, 1, 5}), View({1, 7, 1}), View({3, 7, 5}));
  test("mixed", View({3, 4, 8}), View({3, 1, 8}), View({3, 4, 8}));
  test("multiple-runs", View({2, 3, 4, 8}), View({1, 3, 1, 8}), View({2, 3, 4, 8}));
  test("middle-odd", View({2, 1, 1, 13}), View({2, 3, 4, 13}), View({2, 3, 4, 13}));
  test("padded", View({3, 7}, {10, 1}), View({7}), View({3, 7}, {1, 4}));
  test("expanded", View({3, 9}, {0, 1}), View({3, 9}), View({3, 9}));
  test("rank-five", View({2, 1, 3, 1, 4}), View({1, 2, 1, 5, 1}), View({2, 2, 3, 5, 4}));

  Storage<T> x(View({32}), 0, 1), y(View({32}), 0, 2), z(View({32}), 0, 0);
  auto a = x.tensor(ctx.device), b = y.tensor(ctx.device), out = z.tensor(ctx.device);
  auto plan = r.prepare<Mul>(ctx, {a, b, out}, {});
  auto reject = [&](Tensor dst) {
    require(!r.can_prepare<Mul>(ctx, {a, b, dst}, {}), "unexpected output acceptance");
    require(!plan.run_if_supported(ctx, {a, b, dst}, {}), "unexpected rebind acceptance");
  };
  reject(a);
  reject(b);
  reject(Tensor(static_cast<T *>(x.gpu.data) + x.start + 1, {32}, a.dtype(), ctx.device));
  reject(Tensor(z.gpu.data, {32}, a.dtype(), ctx.device, {0}));
  reject(Tensor(z.gpu.data, {31}, a.dtype(), ctx.device));
  // Exercise each alignment check in isolation. Inputs are unchanged on
  // rejection, including when a writable view would start inside an input.
  x.verify("rejected alias");
  y.verify("rejected alias");
  for (unsigned mask : {1, 2, 4}) {
    Storage<T> left(View({32}), mask == 1, 1), right(View({32}), mask == 2, 2),
        result(View({32}), mask == 4, 0);
    for (unsigned i = 0; i < 32; ++i)
      result.host[result.start + i] = encode<T>(decode(left.host[left.start + i]) *
                                                decode(right.host[right.start + i]));
    plan.run(ctx, {left.tensor(ctx.device), right.tensor(ctx.device), result.tensor(ctx.device)});
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    result.verify("single offset");
  }

  // Midpoints rounding down/up in BF16, overflow, underflow, and a 0/1
  // mask (including 0 * infinity, which must remain NaN).
  const float values[] = {1.015625f, 1.0078125f, 0x1.fep127f, 0x1p-126f, 0x1p-133f,
                          std::numeric_limits<float>::infinity(), -3, -0.f};
  const float factors[] = {1.25f, 1.5f, 2, 0.5f, 0.5f, 0, 0, 1};
  for (unsigned i = 0; i < 32; ++i) {
    x.host[x.start + i] = encode<T>(values[i % 8]);
    y.host[y.start + i] = encode<T>(factors[i % 8]);
    z.host[z.start + i] = encode<T>(decode(x.host[x.start + i]) * decode(y.host[y.start + i]));
  }
  check(mcMemcpy(x.gpu.data, x.host.data(), x.host.size() * sizeof(T), mcMemcpyHostToDevice));
  check(mcMemcpy(y.gpu.data, y.host.data(), y.host.size() * sizeof(T), mcMemcpyHostToDevice));
  plan.run(ctx, {a, b, out});
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  z.verify("ties and masks");
  plan.run(ctx, {a, a, out});
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  for (unsigned i = 0; i < 32; ++i) {
    const auto value = decode(x.host[x.start + i]);
    z.host[z.start + i] = encode<T>(value * value);
  }
  z.verify("shared reads");
}
} // namespace

int main() {
  try {
    int count = 0;
    check(mcGetDeviceCount(&count));
    require(count == 1, "isolate one device before testing");
    check(mcSetDevice(0));
    Stream stream;
    Context ctx{Device(Device::Type::kMetax, 0)};
    ctx.stream = stream.value;
    sdk::Registry local;
    sdk::register_local_providers(local);
    local.freeze();
    run<std::uint16_t>(local, ctx);
    run<Half>(local, ctx);
    run<float>(local, ctx);
    test_square_rebind(local, ctx);
    std::cout << "PASS MetaX Mul BF16 FP16 FP32\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
