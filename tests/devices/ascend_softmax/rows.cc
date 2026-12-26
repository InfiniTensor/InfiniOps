#include <infini/ops/contracts/softmax.h>
#include "../ascend_common/device_fixture.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Contract = contracts::Softmax;
using BF16 = infini::rt::BFloat16;
const Policy rows{"ascend_vector.ascend.reduction.softmax.rows"};
const Policy aclnn{std::string("pilot.ascend.softmax.0:") + Contract::hash};

// Use synchronous transfers for pageable host data. Only kernel submissions
// are asynchronous, with an explicit stream fence before reading results.
template<class T> struct Storage {
  struct Release { void operator()(T *p) const { rt::Free(p); } };
  std::unique_ptr<T, Release> data;
  size_t count;
  explicit Storage(size_t size) : count(size) {
    void *ptr = nullptr;
    check(rt::Malloc(&ptr, size * sizeof(T)), "allocation");
    data.reset(static_cast<T *>(ptr));
  }
  explicit Storage(const std::vector<T> &v) : Storage(v.size()) { write(v); }
  void write(const std::vector<T> &v, size_t start = 0) {
    require(start + v.size() <= count, "upload bounds");
    check(rt::Memcpy(data.get() + start, v.data(), v.size() * sizeof(T),
                     rt::kMemcpyHostToDevice), "upload");
  }
  std::vector<T> read(size_t start = 0, size_t size = 0) const {
    std::vector<T> v(size ? size : count);
    require(start + v.size() <= count, "download bounds");
    check(rt::Memcpy(v.data(), data.get() + start, v.size() * sizeof(T),
                     rt::kMemcpyDeviceToHost), "download");
    return v;
  }
  Tensor view(Device d, const Tensor::Shape &shape, DataType type) const {
    return Tensor(data.get(), shape, type, d);
  }
};

template<class T> T encode(float x) {
  if constexpr (std::is_same_v<T, float>) return x;
  else return T::FromFloat(x);
}
template<class T> float decode(T x) {
  if constexpr (std::is_same_v<T, float>) return x;
  else return x.ToFloat();
}

// First quantize the input to storage, then compute the complete reference
// (including exp and the denominator) in double independently of the device.
template<class T>
void make_row(T *x, double *ref, size_t width, unsigned seed, bool special) {
  constexpr auto inf = std::numeric_limits<float>::infinity();
  const auto mode = special ? seed % 11 : 10;
  double maximum = -inf;
  for (size_t j = 0; j < width; ++j) {
    float value = (int((j * 137 + seed * 31) % 1019) - 509) / 64.f;
    switch (mode) {
      case 0: value = -inf; break;
      case 1: if (j == width - 1) value = inf; break;
      case 2: if (j == width / 2) value = std::numeric_limits<float>::quiet_NaN(); break;
      case 3: value = j == 0 ? -8000.f : -inf; break;
      case 4: value = -1000.f; break;
      case 5: value = j % 2 ? -3.e38f : 3.e38f; break;
      case 6: value += 4000.f; break;
      case 7: if (j % 3) value = -inf; break;
      case 8: value = -value * value; break;
      case 9: value = j + 1 == width ? 0.f : -1.f; break;
      default: if (j > seed % width && seed % 3 == 0) value = -inf;
    }
    x[j] = encode<T>(value);
    maximum = std::max(maximum, double(decode(x[j])));
  }
  double denom = 0;
  for (size_t j = 0; j < width; ++j)
    denom += (ref[j] = std::exp(double(decode(x[j])) - maximum));
  for (size_t j = 0; j < width; ++j) ref[j] /= denom;
}

struct Errors {
  double max_abs = 0, max_rel = 0;
  size_t nan = 0, zeros = 0;
  template<class T>
  void compare(const std::vector<T> &actual, const std::vector<double> &ref,
               size_t offset = 0) {
    constexpr double rtol = sizeof(T) == 2 ? .004 : 3e-6;
    require(actual.size() <= ref.size(), "output length");
    for (size_t i = 0; i < actual.size(); ++i) {
      const double v = decode(actual[i]), e = ref[i], diff = std::abs(v - e);
      if (std::isnan(e) && std::isnan(v)) { ++nan; continue; }
      if (e == 0 && v == 0) { ++zeros; continue; }
      if (!(e > 0 && v >= 0 && diff <= rtol * e + 2e-37)) {
        std::cerr << std::setprecision(12) << "index=" << offset + i << " actual=" << v
                  << " reference=" << e << '\n';
        throw std::runtime_error("FP64 mismatch");
      }
      max_abs = std::max(max_abs, diff);
      if (e >= 1e-35) max_rel = std::max(max_rel, diff / e);
    }
  }
  void report() const {
    std::cout << " max_abs=" << max_abs << " max_rel=" << max_rel
              << " NaNs=" << nan << " zeros=" << zeros << '\n';
  }
};

template<class T>
void regression(const Context &c, DataType dtype, const Policy &policy) {
  const auto &reg = sdk::global_registry();
  constexpr unsigned n = 83;
  Errors errors;
  std::cout << "regression " << policy.provider_id << " bytes=" << sizeof(T) << '\n';
  for (unsigned w : {1, 2, 7, 8, 15, 16, 17, 63, 64, 65, 127, 128, 129, 316, 330, 511,
                     512, 513, 577, 1023, 1024, 1025, 1535, 1536, 1537, 2048, 2049, 4032, 4095, 4096}) {
    const unsigned span = n * w, shift = span + 33;
    std::vector<T> init(shift + span + 32, encode<T>(7.f));
    auto x = init;
    std::vector<double> expected(init.size(), 7.);
    for (unsigned offset : {0u, shift})
      for (unsigned i = 0; i < n; ++i) {
        const auto start = offset + i * w;
        make_row(&x[start], &expected[start], w, i + (offset ? 5 : 0), true);
      }
    Storage<T> input(x), output(init);
    auto view = [&](Storage<T> &b, unsigned off) {
      return Tensor(b.data.get() + off, {n, w}, dtype, c.device);
    };
    Contract::Args a{view(input, 0), view(output, 0)};
    Contract::Args b{view(input, shift), view(output, shift)};
    auto plan = reg.prepare<Contract>(c, a, {w % 2 ? -1 : 1}, policy);
    require(plan.provider_id() == policy.provider_id, "regression route");
    plan.call(c, a);
    plan.call(c, b);
    check(rt::StreamSynchronize(c.stream), "synchronize rebinds");
    auto copy = input.read(), y = output.read();
    require(!std::memcmp(copy.data(), x.data(), x.size() * sizeof(T)), "input modified");
    for (unsigned i = span; i < shift; ++i) require(decode(y[i]) == 7, "inner guard");
    for (unsigned i = shift + span; i < y.size(); ++i) require(decode(y[i]) == 7, "end guard");
    std::cout << " " << w;
    errors.compare(y, expected);
  }
  errors.report();
}

void eligibility(const Context &c) {
  const auto &reg = sdk::global_registry();
  const auto d = c.device;
  const auto f = DataType::kFloat32;
  Storage<float> x({1, 1, 1, 1, 0}), y({0, 0, 0, 0, 0});
  auto a = x.view(d, {2, 2}, f), b = y.view(d, {2, 2}, f);
  auto can = [&](Tensor t, Tensor u, int dim = -1) {
    return bool(reg.can_prepare<Contract>(c, {t, u}, {dim}, rows));
  };
  require(!reg.can_prepare<Contract>(Context(d), {a, b}, {}, rows), "missing stream");
  require(!can(a, b, 0) && !can(a, b, -3) && !can(a, b, 2), "axis");
  require(reg.prepare<Contract>(c, {a, b}, {0}).provider_id() == aclnn.provider_id,
          "general axis fallback");
  Tensor trans(a.data(), {2, 2}, f, d, {1, 2});
  Tensor partial(x.data.get() + 1, {2, 2}, f, d);
  require(!can(trans, b) && !can(a, Tensor(b.data(), {2, 2}, f, d, {1, 2})), "strided");
  require(!can(a, a) && !can(a, partial), "alias");
  for (auto w : {0u, 4097u}) {
    Tensor t(nullptr, {1, w}, f, d);
    require(!can(t, t), "unsupported width");
  }
  Tensor half(nullptr, {2, 2}, DataType::kFloat16, d);
  Tensor huge(nullptr, {1048576, 4096}, f, d);
  require(!can(half, half) && !can(a, half) && !can(huge, huge), "dtype or indexing");
  auto plan = reg.prepare<Contract>(c, {a, b}, {}, rows);
  require(!plan.run_if_supported(c, {a, partial}, {}) &&
          !plan.run_if_supported(c, {trans, b}, {}), "bad rebind");
  plan.call(c, {a, b});
  plan.call(c, {b, a});
  check(rt::StreamSynchronize(c.stream), "dependent runs");
  for (const auto &values : {x.read(), y.read()})
    for (int i = 0; i < 4; ++i) require(values[i] == .5f, "stream ordering");
  std::cout << "PASS eligibility, rebind, dependency, fallback\n";
}

double report(const std::string &id, std::vector<double> times) {
  std::cout << "provider=" << id << " raw_us=";
  for (double t : times) std::cout << t << ',';
  std::sort(times.begin(), times.end());
  const double median = times[times.size() / 2];
  std::cout << " median_us=" << median << '\n';
  return median;
}

template<class T>
void benchmark(const Context &c, DataType dtype, unsigned w, size_t heads) {
  const size_t total = heads * w * w, slab = 256 * w;
  const Tensor::Shape shape{1, heads, w, w};
  Storage<T> x(total), y(total);
  std::vector<T> input(slab), sentinel(slab, encode<T>(7.f));
  std::vector<double> ref(slab);
  for (unsigned r = 0; r < 256; ++r)
    make_row(input.data() + r * w, ref.data() + r * w, w, r, false);
  for (size_t i = 0; i < total; i += slab) {
    make_row(input.data(), ref.data(), w, 258 + i / slab, false);
    input.resize(std::min(slab, total - i));
    x.write(input, i);
  }
  Contract::Args a{x.view(c.device, shape, dtype), y.view(c.device, shape, dtype)};
  const auto &reg = sdk::global_registry();
  auto baseline = reg.prepare<Contract>(c, a, {-1});
  auto candidate = reg.prepare<Contract>(c, a, {-1}, rows);
  require(baseline.provider_id() == aclnn.provider_id && candidate.provider_id() == rows.provider_id &&
          !candidate.workspace_size_in_bytes(), "unexpected route or scratch");
  std::cout << "shape=1x" << heads << 'x' << w << 'x' << w
            << " dtype=" << (sizeof(T) == 2 ? "BF16" : "FP32") << '\n';
  auto submit = [&](auto &plan) {
    plan.call(c, a);
    check(rt::StreamSynchronize(c.stream), "finish softmax");
  };
  for (auto *p : {&baseline, &candidate}) {
    for (size_t i = 0; i < total; i += slab) {
      sentinel.resize(std::min(slab, total - i), encode<T>(7.f));
      y.write(sentinel, i);
    }
    submit(*p);
    Errors errors;
    for (size_t i = 0; i < total; i += slab) {
      make_row(input.data(), ref.data(), w, 258 + i / slab, false);
      errors.compare(y.read(i, std::min(slab, total - i)), ref, i);
    }
    std::cout << "verified=" << p->provider_id() << " elements=" << total
              << " plan_workspace=" << p->workspace_size_in_bytes();
    errors.report();
  }
  using Clock = std::chrono::steady_clock;
  std::vector<double> base, custom;
  for (int i = -7; i < 31; ++i) {
    auto time = [&](auto &p, auto &values) {
      const auto start = Clock::now();
      submit(p);
      const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start);
      if (i >= 0) values.push_back(elapsed.count());
    };
    if (i % 2) time(candidate, custom);
    time(baseline, base);
    if (!(i % 2)) time(candidate, custom);
  }
  const auto b = report(baseline.provider_id(), base);
  const auto t = report(candidate.provider_id(), custom);
  std::cout << "ratio=" << b / t << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "pass isolated device index and check|bench");
    const auto d = select_device(std::stoi(argv[1]));
    Stream stream;
    Context c(d);
    c.stream = stream.value;
    std::cout << std::unitbuf << std::setprecision(9);
    const std::string mode = argv[2];
    if (mode == "check") {
      for (const auto &policy : {aclnn, rows}) {
        regression<float>(c, DataType::kFloat32, policy);
        regression<BF16>(c, DataType::kBFloat16, policy);
      }
      eligibility(c);
    } else {
      require(mode == "bench", "invalid mode");
      for (unsigned w : {4096, 1025, 316, 330}) {
        const unsigned heads = w > 512 ? 16 : 8;
        benchmark<float>(c, DataType::kFloat32, w, heads);
        benchmark<BF16>(c, DataType::kBFloat16, w, heads);
      }
    }
    std::cout << "PASS " << mode << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
