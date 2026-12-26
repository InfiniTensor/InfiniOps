#include <infini/ops/contracts/silu_and_mul.h>
#include <infini/ops/contracts/silu_and_mul_backward.h>
#include <acl/acl.h>
#include <aclnnop/aclnn_swi_glu.h>
#include <aclnnop/aclnn_swi_glu_grad.h>
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using F = contracts::SiluAndMul;
using B = contracts::SiluAndMulBackward;
using BF = infini::rt::BFloat16;
using FP = infini::rt::Float16;
const Policy forward{"ascend.aclnn.swiglu"}, backward{"ascend.aclnn.swiglu_grad"};
const Device device(Device::Type::kAscend, 0);
int hits[2]{};
aclrtStream expected_stream{};

void require(bool ok, const char *what) {
  if (!ok) throw std::runtime_error(what);
}
void check(aclError status) {
  if (status) throw std::runtime_error("ACL error " + std::to_string(status));
}

// Count actual dispatches from the installed SDK and forward to the real DSO.
template<class Fn>
Fn resolve(const char *name) {
  void *symbol = dlsym(RTLD_NEXT, name);
  Dl_info info{};
  require(symbol && dladdr(symbol, &info) && std::strstr(info.dli_fname, "/libopapi.so"),
          "unexpected ACLNN library");
  std::cout << name << " resolves to " << info.dli_fname << '\n';
  return reinterpret_cast<Fn>(symbol);
}
} // namespace

extern "C" aclnnStatus aclnnSwiGlu(void *w, uint64_t bytes, aclOpExecutor *op, aclrtStream s) {
  static auto real = resolve<decltype(&aclnnSwiGlu)>("aclnnSwiGlu");
  require(s == expected_stream && w && bytes == (16u << 20), "bad forward binding");
  ++hits[0];
  return real(w, bytes, op, s);
}
extern "C" aclnnStatus aclnnSwiGluGrad(void *w, uint64_t bytes, aclOpExecutor *op, aclrtStream s) {
  static auto real = resolve<decltype(&aclnnSwiGluGrad)>("aclnnSwiGluGrad");
  require(s == expected_stream && w && bytes == (16u << 20), "bad backward binding");
  ++hits[1];
  return real(w, bytes, op, s);
}

namespace {
std::shared_ptr<void> allocate(std::size_t bytes) {
  void *p{};
  check(aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
  return {p, [](void *ptr) { check(aclrtFree(ptr)); }};
}

template<class T>
T encode(float x) {
  if constexpr (std::is_same_v<T, float>) return x;
  else return T::FromFloat(x);
}
template<class T>
float decode(T x) {
  if constexpr (std::is_same_v<T, float>) return x;
  else return x.ToFloat();
}

template<class T>
struct Buffer {
  std::size_t rows, width, pitch;
  std::vector<T> host;
  std::shared_ptr<void> data;
  Tensor tensor;

  Buffer(std::size_t r, std::size_t w, std::size_t gap, DataType dtype, int rank)
      : rows(r), width(w), pitch(w + gap),
        host(r * pitch + 4, encode<T>(-97)), data(allocate(host.size() * sizeof(T))),
        tensor(view(dtype, rank)) {}

  Tensor view(DataType dtype, int rank) {
    auto *p = static_cast<T *>(data.get()) + 1;
    if (rank == 1) return Tensor(p, {width}, dtype, device);
    if (rank == 3) return Tensor(p, {2, rows / 2, width}, dtype, device);
    return Tensor(p, {rows, width}, dtype, device, {static_cast<std::ptrdiff_t>(pitch), 1});
  }
  void upload(unsigned seed = 0) {
    if (seed) {
      for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t i = 0; i < width; ++i) {
          seed = seed * 1664525u + 1013904223u;
          host[1 + r * pitch + i] = encode<T>((int(seed >> 20) - 2048) / 512.f);
        }
    }
    auto bytes = host.size() * sizeof(T);
    check(aclrtMemcpy(data.get(), bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
  }
  double get(std::size_t r, std::size_t col) const { return decode(host[1 + r * pitch + col]); }
  std::vector<T> read() const {
    std::vector<T> values(host.size());
    const auto bytes = host.size() * sizeof(T);
    check(aclrtMemcpy(values.data(), bytes, data.get(), bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    return values;
  }
  void unchanged() const {
    require(!std::memcmp(read().data(), host.data(), host.size() * sizeof(T)), "input or fence changed");
  }
  std::vector<T> checked_output() const {
    auto values = read();
    for (std::size_t i = 0; i < host.size(); ++i)
      if (!i || i > rows * pitch || (i - 1) % pitch >= width)
        require(decode(values[i]) == -97, "padding or fence changed");
    return values;
  }
};

template<class T>
struct Data {
  Buffer<T> x, dy, y, dx;
  Data(std::size_t rows, std::size_t width, int rank, int gap, DataType type, int seed)
      : x(rows, 2 * width, gap, type, rank), dy(rows, width, gap, type, rank),
        y(rows, width, gap, type, rank), dx(rows, 2 * width, gap, type, rank) {
    x.upload(seed);
    dy.upload(seed + 1);
    y.upload();
    dx.upload();
  }

  void verify() const {
    x.unchanged();
    dy.unchanged();
    auto out = y.checked_output(), grad = dx.checked_output();
    double max_abs = 0, max_scaled = 0;
    std::size_t different = 0, distinguish = 0;
    auto compare = [&](T actual, double exact, double staged) {
      const double rounded = decode(encode<T>(exact));
      const double delta = std::abs(decode(actual) - rounded);
      const double scaled = delta / (1 + std::abs(rounded));
      max_abs = std::max(max_abs, delta);
      max_scaled = std::max(max_scaled, scaled);
      different += delta != 0;
      if constexpr (!std::is_same_v<T, float>)
        distinguish += rounded != staged && decode(actual) == rounded;
      const auto tol = std::is_same_v<T, BF> ? 0.008 : std::is_same_v<T, FP> ? 0.001 : 0.00001;
      require(scaled <= tol, "numerical error outside tolerance");
    };
    auto round = [](double value) -> double { return decode(encode<T>(value)); };
    for (std::size_t r = 0; r < y.rows; ++r) {
      for (std::size_t i = 0; i < y.width; ++i) {
        const double g = x.get(r, i), v = x.get(r, i + y.width), d = dy.get(r, i);
        const double s = 1 / (1 + std::exp(-g)), f = g * s, df = s * (1 + g * (1 - s));
        const auto j = 1 + r * dx.pitch + i;
        compare(out[1 + r * y.pitch + i], f * v, round(round(f) * v));
        compare(grad[j], d * v * df, round(round(d * v) * df));
        compare(grad[j + y.width], d * f, round(d * round(f)));
      }
    }
    std::cout << "elements=" << 3 * y.rows * y.width << " max_abs=" << max_abs
              << " max_scaled=" << max_scaled << " rounded_differences=" << different
              << " single_round_witnesses=" << distinguish << '\n';
    if (!std::is_same_v<T, float> && y.rows * y.width >= 256)
      require(distinguish > y.rows * y.width / 4, "no evidence for single rounding");
  }
};

// Round the vendor FP32 result once on the host. This separates storage
// rounding from the FP32 exponential/derivative approximation measured above.
template<class T>
void compare_fp32(Context ctx, const Data<T> &reduced) {
  const auto &reg = sdk::global_registry();
  const auto rows = reduced.y.rows, width = reduced.y.width;
  Data<float> wide(rows, width, 2, 0, DataType::kFloat32, 1);
  auto widen = [&](const Buffer<T> &src, Buffer<float> &dst) {
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t j = 0; j < src.width; ++j)
        dst.host[1 + r * dst.pitch + j] = src.get(r, j);
    dst.upload();
  };
  widen(reduced.x, wide.x);
  widen(reduced.dy, wide.dy);
  auto f = reg.prepare<F>(ctx, {wide.x.tensor, wide.y.tensor}, {}, forward);
  auto b = reg.prepare<B>(ctx, {wide.dy.tensor, wide.x.tensor, wide.dx.tensor}, {}, backward);
  f.run(ctx, {wide.x.tensor, wide.y.tensor});
  b.run(ctx, {wide.dy.tensor, wide.x.tensor, wide.dx.tensor});
  check(aclrtSynchronizeStream(ctx.stream));
  wide.x.unchanged();
  wide.dy.unchanged();
  auto count = [&](const Buffer<T> &src, const Buffer<float> &dst, bool gradient) {
    auto small = src.checked_output();
    auto large = dst.checked_output();
    std::size_t differences = 0;
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t j = 0; j < src.width; ++j) {
        const auto actual = small[1 + r * src.pitch + j];
        const auto fp32 = large[1 + r * dst.pitch + j];
        const auto rounded = encode<T>(fp32);
        if (actual.bits == rounded.bits) continue;
        ++differences;
        // The fused derivative may differ from the FP32 kernel by one
        // FP32 step at a storage midpoint. Exclude staged rounding and
        // all differences away from this boundary, even within tolerance.
        const float midpoint = (decode(actual) + decode(rounded)) * 0.5f;
        std::cout << "rounding boundary row=" << r << " col=" << j
                  << " fp32=" << std::hexfloat << fp32 << " midpoint=" << midpoint
                  << std::defaultfloat << " stored=" << actual.bits << " fp32_cast=" << rounded.bits << '\n';
        require(gradient && j < width && std::abs(int(actual.bits) - int(rounded.bits)) == 1 &&
                std::nextafter(fp32, midpoint) == midpoint,
                "unexpected deviation from single-rounded ACLNN FP32");
      }
    return differences;
  };
  const auto y = count(reduced.y, wide.y, false), dx = count(reduced.dx, wide.dx, true);
  std::cout << "rounded ACLNN FP32 differences y=" << y << " dx=" << dx << '\n';
}

template<class Call>
void measure(const char *name, aclrtStream stream, Call call) {
  using Clock = std::chrono::steady_clock;
  for (int i = 0; i < 5; ++i) call();
  check(aclrtSynchronizeStream(stream));
  std::vector<double> us;
  for (int i = 0; i < 15; ++i) {
    const auto start = Clock::now();
    for (int j = 0; j < 10; ++j) call();
    check(aclrtSynchronizeStream(stream));
    us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count() / 10);
  }
  std::cout << name << " us_per_call";
  for (double value : us) std::cout << " " << value;
  std::sort(us.begin(), us.end());
  std::cout << " median=" << us[7] << " p90=" << us[13] << '\n';
}

template<class T>
void exercise(Context ctx, aclrtStream other, DataType type, const char *name,
              int rows, int width, int rank, int gap, bool bench = false) {
  std::cout << name << " rank=" << rank << " rows=" << rows << " width=" << width
            << " gap=" << gap << '\n';
  Data<T> a(rows, width, rank, gap, type, 105), b(rows, width, rank, gap, type, 209);
  const auto &reg = sdk::global_registry();
  auto f = reg.prepare<F>(ctx, {a.x.tensor, a.y.tensor}, {}, forward);
  auto g = reg.prepare<B>(ctx, {a.dy.tensor, a.x.tensor, a.dx.tensor}, {}, backward);
  require(f.provider_id() == forward.provider_id && g.provider_id() == backward.provider_id &&
          !f.capture_safe() && !g.capture_safe(), "unexpected plan identity or capture policy");
  const int nf = hits[0], ng = hits[1];
  for (auto *p : {&a, &b}) {
    if (p == &b) ctx.stream = other;
    expected_stream = ctx.stream;
    f.run(ctx, {p->x.tensor, p->y.tensor});
    g.run(ctx, {p->dy.tensor, p->x.tensor, p->dx.tensor});
    check(aclrtSynchronizeStream(ctx.stream));
  }
  require(hits[0] - nf == 2 * (gap ? rows : 1) && hits[1] - ng == hits[0] - nf,
          "unexpected number of submissions");
  a.verify();
  b.verify();
  if constexpr (!std::is_same_v<T, float>) {
    compare_fp32(ctx, a);
    compare_fp32(ctx, b);
  }
  if (bench) {
    measure("forward", other, [&] { f.run(ctx, {b.x.tensor, b.y.tensor}); });
    measure("backward", other, [&] { g.run(ctx, {b.dy.tensor, b.x.tensor, b.dx.tensor}); });
    b.verify();
  }
}

void check_layout_fallback(Context ctx) {
  // The cached dense plan must decline changed metadata without writing.
  // The caller can then prepare the row-padded path under the same policy.
  const auto &reg = sdk::global_registry();
  const auto type = DataType::kFloat32;
  Data<float> plain(3, 11, 2, 0, type, 401), strided(3, 11, 2, 5, type, 401);
  auto f = reg.prepare<F>(ctx, {plain.x.tensor, plain.y.tensor}, {}, forward);
  auto g = reg.prepare<B>(ctx, {plain.dy.tensor, plain.x.tensor, plain.dx.tensor}, {}, backward);
  const F::Args fa{plain.x.tensor, strided.y.tensor};
  const B::Args ba{plain.dy.tensor, strided.x.tensor, strided.dx.tensor};
  const auto before = hits[0] + hits[1];
  require(!f.run_if_supported(ctx, fa, {}) && !g.run_if_supported(ctx, ba, {}) &&
          hits[0] + hits[1] == before, "metadata miss submitted");
  strided.y.unchanged();
  strided.dx.unchanged();
  expected_stream = ctx.stream;
  reg.prepare<F>(ctx, fa, {}, forward).run(ctx, fa);
  reg.prepare<B>(ctx, ba, {}, backward).run(ctx, ba);
  check(aclrtSynchronizeStream(ctx.stream));
  require(hits[0] + hits[1] == before + 6, "expected exactly three rows per direction");
  plain.x.unchanged();
  plain.dy.unchanged();
  strided.verify();
  std::cout << "dense plan miss and mixed-pitch reprepare PASS" << std::endl;
}

void reject_bindings(Context ctx, aclrtContext owner, aclrtContext foreign, aclrtStream wrong) {
  const auto &reg = sdk::global_registry();
  const auto type = DataType::kFloat32;
  Data<float> a(2, 2, 2, 0, type, 19);
  auto &x = a.x.tensor, &dy = a.dy.tensor, &dx = a.dx.tensor, &y = a.y.tensor;
  const F::Args fa{x, y};
  const B::Args ba{dy, x, dx};
  auto f = reg.prepare<F>(ctx, fa, {}, forward);
  auto g = reg.prepare<B>(ctx, ba, {}, backward);
  auto miss = [&](const Context &bad) {
    require(!f.run_if_supported(bad, fa, {}) && !g.run_if_supported(bad, ba, {}),
            "invalid binding reached submission");
  };
  const auto before = hits[0] + hits[1];
  require(f.workspace_size_in_bytes() == ctx.workspace_size_in_bytes &&
          g.workspace_size_in_bytes() == ctx.workspace_size_in_bytes, "workspace requirement differs");
  auto bad = ctx;
  bad.stream = nullptr;
  miss(bad);
  bad.stream = wrong;
  std::uint32_t flag = 0;
  auto status = aclrtGetStreamOverflowSwitch(wrong, &flag);
  std::cout << "same-device foreign stream overflow query status=" << status << '\n';
  require(status != ACL_SUCCESS && !reg.can_prepare<F>(bad, fa, {}, forward) &&
          !reg.can_prepare<B>(bad, ba, {}, backward), "foreign stream qualified");
  miss(bad);
  check(aclrtSetCurrentContext(foreign));
  miss(bad);
  check(aclrtSetCurrentContext(owner));
  bad = ctx;
  bad.workspace_size_in_bytes--;
  miss(bad);
  bad = ctx;
  bad.workspace = static_cast<char *>(bad.workspace) + 1;
  miss(bad);
  bad.workspace = a.x.data.get();
  miss(bad);
  Tensor alias(static_cast<float *>(x.data()) + 1, {2, 2}, type, device);
  Tensor dx_alias(dy.data(), {2, 4}, type, device);
  Tensor transposed(y.data(), {2, 2}, type, device, {1, 2});
  Tensor overlap(dx.data(), {2, 4}, type, device, {1, 1});
  Tensor strided(x.data(), {2, 4}, type, device, {1, 2});
  Tensor no_data(nullptr, {2, 4}, type, device);
  Tensor unaligned(static_cast<char *>(x.data()) + 1, {2, 4}, type, device);
  Tensor wrong_dtype(dx.data(), {2, 4}, DataType::kFloat16, device);
  Tensor wrong_leading(y.data(), {1, 2}, type, device);
  Tensor wrong_strides(y.data(), {2, 2}, type, device, {2});
  require(!f.run_if_supported(ctx, {unaligned, y}, {}) &&
          !reg.can_prepare<B>(ctx, {dy, x, wrong_dtype}, {}, backward) &&
          !reg.can_prepare<B>(ctx, {wrong_leading, x, dx}, {}, backward) &&
          !reg.can_prepare<F>(ctx, {x, wrong_strides}, {}, forward) &&
          !f.run_if_supported(ctx, {x, alias}, {}) &&
          !g.run_if_supported(ctx, {dy, x, x}, {}) &&
          !g.run_if_supported(ctx, {dy, x, dx_alias}, {}) &&
          !g.run_if_supported(ctx, {dy, x, overlap}, {}) &&
          !g.run_if_supported(ctx, {dy, no_data, dx}, {}) &&
          !f.run_if_supported(ctx, {strided, y}, {}) &&
          !reg.can_prepare<F>(ctx, {x, transposed}, {}, forward) &&
          !reg.can_prepare<B>(ctx, {dy, strided, dx}, {}, backward) &&
          !reg.can_prepare<F>(ctx, fa, {}, Policy{"unavailable"}),
          "invalid storage, layout or policy accepted");
  Tensor empty(x.data(), {2, 0}, type, device);
  auto e = reg.prepare<B>(ctx, {empty, empty, empty}, {}, backward);
  require(!e.workspace_size_in_bytes(), "empty gradient requested workspace");
  e.run(ctx, {empty, empty, empty});
  require(hits[0] + hits[1] == before, "miss or empty binding submitted");
  a.y.unchanged();
  a.dx.unchanged();
  expected_stream = ctx.stream;
  require(f.run_if_supported(ctx, fa, {}) && g.run_if_supported(ctx, ba, {}), "valid rebind rejected");
  check(aclrtSynchronizeStream(ctx.stream));
  a.verify();
  std::cout << "rejections, empty no-op and recovery PASS\n";
}
} // namespace

int main(int argc, char **argv) try {
  std::cout << std::unitbuf;
  check(aclInit(nullptr));
  std::uint32_t count = 0;
  check(aclrtGetDeviceCount(&count));
  require(count == 1, "isolate one device before running this test");
  aclrtContext owner{}, foreign{};
  aclrtStream first{}, second{}, wrong{};
  check(aclrtCreateContext(&owner, 0));
  check(aclrtCreateStream(&first));
  check(aclrtCreateStream(&second));
  check(aclrtCreateContext(&foreign, 0));
  check(aclrtCreateStream(&wrong));
  check(aclrtSetCurrentContext(owner));
  {
    const bool variant_only = argc == 2 && std::string(argv[1]) == "--variant-only";
    const auto &reg = sdk::global_registry();
    require(reg.has_default(F::key, device.type()) != variant_only &&
            reg.has_default(B::key, device.type()), "unexpected registry defaults");
    std::cout << "variant_only=" << variant_only << " SDK " << F::hash << " " << B::hash << '\n';
    Context ctx(device);
    ctx.stream = first;
    ctx.workspace_size_in_bytes = 16u << 20;
    auto scratch = allocate(ctx.workspace_size_in_bytes);
    ctx.workspace = scratch.get();
    reject_bindings(ctx, owner, foreign, wrong);
    check_layout_fallback(ctx);
    exercise<float>(ctx, second, DataType::kFloat32, "FP32", 1, 3, 1, 0);
    exercise<float>(ctx, second, DataType::kFloat32, "FP32", 6, 257, 3, 0);
    exercise<FP>(ctx, second, DataType::kFloat16, "FP16", 4, 1031, 2, 0);
    exercise<BF>(ctx, second, DataType::kBFloat16, "BF16", 4, 257, 2, 3);
    exercise<BF>(ctx, second, DataType::kBFloat16, "BF16", 64, 12288, 2, 0, !variant_only);
    std::cout << "aclnnSwiGlu=" << hits[0] << " aclnnSwiGluGrad=" << hits[1] << '\n';
  }
  check(aclrtDestroyStream(first));
  check(aclrtDestroyStream(second));
  check(aclrtSetCurrentContext(foreign));
  check(aclrtDestroyStream(wrong));
  check(aclrtDestroyContext(foreign));
  check(aclrtSetCurrentContext(owner));
  check(aclrtDestroyContext(owner));
  check(aclFinalize());
  std::cout << "PASS\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "FAIL " << e.what() << '\n';
  return 1;
}
