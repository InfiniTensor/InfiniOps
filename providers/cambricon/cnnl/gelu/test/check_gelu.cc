#include "device.h"
#include <infini/ops/contracts/gelu.h>
#ifdef INFINIOPS_LOCAL_PROVIDERS
#include <infini/ops/local_providers.h>
#endif
#include <cnnl.h>
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using G = contracts::Gelu;
using Word = std::uint16_t;
const Policy cnnl{"cambricon.cnnl.gelu.high_precision"};
const Policy bang{std::string("pilot.cambricon.gelu.0:") + G::hash};
const Device dev(Device::Type::kCambricon, 0);
constexpr auto bf = DataType::kBFloat16;

void identify() {
  use_isolated_card();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (int i = 0; i < 16; ++i)
    std::snprintf(uuid + 2 * i, 3, "%02x", static_cast<unsigned char>(prop.uuid.uuid[i]));
  const auto expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID");
  require(expected && !std::strcmp(uuid, expected), "device UUID mismatch");
  int major, minor, patch;
  cnnlGetLibVersion(&major, &minor, &patch);
  Dl_info info{};
  require(dladdr(reinterpret_cast<void *>(cnnlActivationForward), &info), "resolve CNNL");
  std::cout << "visible=1 device=" << prop.name << " uuid=" << uuid << " CNNL="
            << major << "." << minor << "." << patch << " path=" << info.dli_fname << '\n';
}

float decode(Word w) {
  std::uint32_t bits = std::uint32_t(w) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

Word rounded(float f) {
  std::uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

double reference(double x, bool approximate) {
  if (!approximate) return 0.5 * x * std::erfc(-x / std::sqrt(2.0));
  return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / std::acos(-1.0)) *
                                     (x + 0.044715 * x * x * x)));
}

struct Stats {
  std::size_t wrong = 0, different = 0, nonfinite = 0, worst = 0;
  double max_abs = 0., max_ratio = 0.;
  void record(Word word, Word got, Word other, bool approx) {
    double x = decode(word), y = decode(got), ref = reference(x, approx);
    different += got != other;
    if (!std::isfinite(x)) {
      nonfinite += !(std::isnan(ref) ? std::isnan(y) : y == ref);
      return;
    }
    double error = std::abs(y - ref);
    double ratio = error / (2e-6 + 0.004 * std::abs(ref));
    if (!std::isfinite(y) || ratio > 1.) {
      if (!wrong) std::cout << "first bad x=" << x << " y=" << y << " ref=" << ref << '\n';
      ++wrong;
    }
    if (ratio > max_ratio) { worst = word; max_ratio = ratio; }
    max_abs = std::max(max_abs, error);
  }
  void print(const char *label) const {
    std::cout << label << " wrong=" << wrong << " special_wrong=" << nonfinite
              << " diff_bits=" << different << " max_abs=" << max_abs
              << " max_scaled=" << max_ratio << " worst_x=" << decode(worst) << '\n';
  }
};

template <typename F> void reject(F f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid binding accepted");
}

void bindings(bool approx, bool automatic, bool standalone) {
  const auto &reg = sdk::global_registry();
  Queue q;
  Context ctx(dev);
  ctx.stream = q.value;
  constexpr std::size_t rows = 32, cols = 128, stride = cols + 3, n = rows * cols;
  std::vector<Word> values(rows * stride, rounded(-3.f)), guard(rows * stride, 0x4351);
  Buffer src(values.size() * 2), dst(src.bytes);
  src.put(values);
  dst.put(guard);
  Tensor x(src.data, {rows, cols}, bf, dev), y(dst.data, {rows, cols}, bf, dev);
  Tensor shifted(static_cast<Word *>(src.data) + 1, {rows, cols}, bf, dev);
  Tensor padded(src.data, {rows, cols}, bf, dev, {stride, 1});
  Tensor padded_out(dst.data, {rows, cols}, bf, dev, {stride, 1});
  Tensor overlap(dst.data, {rows, cols}, bf, dev, {1, 1});
  Tensor half(src.data, {rows, cols}, DataType::kFloat16, dev);
  Tensor half_out(dst.data, {rows, cols}, DataType::kFloat16, dev);
  Tensor huge(nullptr, {std::size_t(1) << 30}, bf, dev);
  Context missing(dev);
  require(!reg.can_prepare<G>(ctx, {x, x}, {approx}, cnnl) &&
          !reg.can_prepare<G>(ctx, {x, shifted}, {approx}, cnnl) &&
          !reg.can_prepare<G>(ctx, {padded, y}, {approx}, cnnl) &&
          !reg.can_prepare<G>(ctx, {x, padded_out}, {approx}, cnnl) &&
          !reg.can_prepare<G>(ctx, {x, overlap}, {approx}, cnnl) &&
          !reg.can_prepare<G>(ctx, {half, half_out}, {approx}, cnnl) &&
          !reg.can_prepare<G>(ctx, {huge, huge}, {approx}, cnnl) &&
          !reg.can_prepare<G>(missing, {x, y}, {approx}, cnnl), "qualification");
  Tensor empty(src.data, {3, 0}, bf, dev), empty_out(dst.data, {3, 0}, bf, dev);
  auto noop = reg.prepare<G>(ctx, {empty, empty_out}, {approx}, cnnl);
  require(!noop.workspace_size_in_bytes(), "empty workspace");
  noop.run(ctx, {empty, empty_out});
  auto p = reg.prepare<G>(ctx, {x, y}, {approx}, cnnl);
  reject([&] { p.run(ctx, {x, shifted}); });
  reject([&] { p.run(ctx, {padded, y}); });
  reject([&] { p.run(missing, {x, y}); });
  reject([&] { p.run(ctx, {x, y}, {!approx}); });
  const auto bytes = p.workspace_size_in_bytes();
  require(bytes == (approx ? 0 : n * 8), "workspace size");
  Buffer scratch(bytes + 256);
  if (bytes) {
    reject([&] { p.run(ctx, {x, y}); });
    auto bad = ctx;
    bad.workspace = scratch.data;
    bad.workspace_size_in_bytes = bytes - 1;
    reject([&] { p.run(bad, {x, y}); });
    bad.workspace_size_in_bytes = bytes;
    for (void *ptr : {src.data, dst.data, static_cast<void *>(static_cast<char *>(scratch.data) + 2)}) {
      bad.workspace = ptr;
      reject([&] { p.run(bad, {x, y}); });
    }
  }
  check(cnrtQueueSync(q.value));
  require(dst.get<Word>() == guard && src.get<Word>() == values, "negative case wrote output");
  bool leased = false;
  ctx.acquire_workspace = [&](std::size_t size) {
    require(size == bytes && !leased, "bad lease request");
    leased = true;
    return WorkspaceLease{std::shared_ptr<void>(scratch.data, [](void *) {}), size};
  };
  p.call(ctx, {x, y});
  check(cnrtQueueSync(q.value));
  require(leased == (bytes != 0), "incorrect scratch lease");
  const Word expected = rounded(static_cast<float>(reference(-3., approx)));
  auto dense = dst.get<Word>();
  for (std::size_t i = 0; i < dense.size(); ++i)
    require(dense[i] == (i < n ? expected : guard[i]), "explicit result or canary");
  std::cout << "tanh=" << approx << " unsupported layout/dtype/alias/bounds/queue, empty, "
            << "negative rebind, workspace, explicit call PASS\n";

  if (standalone) {
    require(!reg.can_prepare<G>(ctx, {x, y}, {approx}), "variant became implicit primary");
    std::cout << "standalone explicit only PASS\n";
    return;
  }
  for (auto use : {sdk::Use::Immediate, sdk::Use::Cached, sdk::Use::Retained}) {
    auto selected = reg.prepare_for<G>(ctx, {x, y}, {approx}, use);
    require(selected.provider_id() == (automatic ? cnnl : bang).provider_id, "routing mode");
  }
  Tensor tiny(src.data, {4095}, bf, dev), small_out(dst.data, {4095}, bf, dev);
  auto small = reg.prepare<G>(ctx, {tiny, small_out}, {approx});
  auto fallback = reg.prepare<G>(ctx, {padded, padded_out}, {approx});
  require(small.provider_id() == bang.provider_id && fallback.provider_id() == bang.provider_id,
          "fallback ID");
  dst.put(guard);
  fallback.run(ctx, {padded, padded_out});
  check(cnrtQueueSync(q.value));
  auto result = dst.get<Word>();
  for (std::size_t i = 0; i < result.size(); ++i)
    require(result[i] == (i % stride < cols ? expected : guard[i]), "strided fallback or padding");
  std::cout << "auto=" << automatic << " immediate/cached/retained PASS small and pitched fallback="
            << fallback.provider_id() << " PASS\n";
}

void domain(bool approx) {
  const auto &reg = sdk::global_registry();
  Queue q;
  Context ctx(dev);
  ctx.stream = q.value;
  constexpr std::size_t n = 65536;
  std::vector<Word> raw(n);
  std::iota(raw.begin(), raw.end(), 0u);
  std::vector<float> cast(n);
  std::transform(raw.begin(), raw.end(), cast.begin(), decode);
  Buffer input(n * 2), out(n * 2), old(n * 2), fp(n * 4), result(n * 4);
  input.put(raw);
  fp.put(cast);
  auto view = [&](Buffer &b) {
    return Tensor(b.data, {n}, b.bytes == n * 2 ? bf : DataType::kFloat32, dev);
  };
  G::Args a{view(input), view(out)}, b{view(input), view(old)}, c{view(fp), view(result)};
  auto p = reg.prepare<G>(ctx, a, {approx}, cnnl);
  auto r = reg.prepare<G>(ctx, b, {approx}, bang);
  auto f = reg.prepare<G>(ctx, c, {approx}, cnnl);
  Buffer ws(p.workspace_size_in_bytes());
  ctx.workspace = ws.data;
  ctx.workspace_size_in_bytes = ws.bytes;
  p.run(ctx, a);
  r.run(ctx, b);
  f.run(ctx, c);
  check(cnrtQueueSync(q.value));
  const auto y = out.get<Word>(), baseline = old.get<Word>();
  const auto z = result.get<float>();
  Stats direct, prior, promoted;
  std::size_t diff = 0;
  for (std::size_t i = 0; i < n; ++i) {
    direct.record(i, y[i], baseline[i], approx);
    prior.record(i, baseline[i], y[i], approx);
    const auto word = std::isnan(z[i]) ? Word(0x7fc0) : rounded(z[i]);
    promoted.record(i, word, baseline[i], approx);
    if (word != y[i] && !(std::isnan(z[i]) && std::isnan(decode(y[i])))) {
      if (diff < 3) std::cout << "BF16 vs FP32 x=" << cast[i] << " direct=" << decode(y[i])
                              << " promoted=" << decode(word) << '\n';
      ++diff;
    }
  }
  std::cout << "domain n=" << n << " tanh=" << approx << " bf16_vs_fp32=" << diff << '\n';
  direct.print("cnnl vs old");
  prior.print("old vs cnnl");
  promoted.print("promoted vs old");
  require(!direct.wrong && !direct.nonfinite && !diff && !prior.wrong && !prior.nonfinite,
          "BF16 domain mismatch");

}
void shape(std::size_t rows, std::size_t cols, bool approx, bool batched, bool automatic) {
  const auto &reg = sdk::global_registry();
  const std::size_t n = rows * cols;
  Queue first, second;
  Context ctx(dev);
  ctx.stream = first.value;
  const Tensor::Shape sizes = batched ? Tensor::Shape{1, rows, cols} : Tensor::Shape{rows, cols};
  std::vector<Word> data(n + 2, 0x44a0), guard(n + 2, 0x7fc1);
  std::mt19937 random(241226);
  std::normal_distribution<float> normal(0.f, 1.5f);
  for (std::size_t i = 1; i <= n; ++i) data[i] = rounded(normal(random));
  data[1] = rounded(-3.f);
  Buffer input(data.size() * 2), out(input.bytes), baseline(input.bytes);
  auto view = [&](Buffer &b, std::size_t offset) {
    return Tensor(static_cast<Word *>(b.data) + offset, sizes, bf, dev);
  };
  auto x = view(input, 1), y = view(out, 1), z = view(baseline, 1);
  auto plan = reg.prepare<G>(ctx, {x, y}, {approx}, automatic ? Policy{} : cnnl);
  auto original = reg.prepare_fixed<G>(ctx, {x, z}, {approx});
  require(plan.provider_id() == cnnl.provider_id && original.provider_id() == bang.provider_id,
          "unexpected GELU selection");
  require(!plan.capture_safe() && !reg.try_automatic<G>(ctx, {x, y}, {approx}, sdk::Use::Retained, true),
          "unexpected capture support");
  Buffer ws(plan.workspace_size_in_bytes());
  ctx.workspace = ws.data;
  ctx.workspace_size_in_bytes = ws.bytes;
  input.put(data);
  out.put(guard);
  baseline.put(guard);
  std::cout << "first queue=" << ctx.stream << '\n';
  plan.run(ctx, {x, y});
  original.run(ctx, {x, z});
  check(cnrtQueueSync(first.value));
  const auto got = out.get<Word>(), old = baseline.get<Word>();
  require(got.front() == guard.front() && got.back() == guard.back() && input.get<Word>() == data,
          "input or guard modified");
  Stats current, previous;
  for (std::size_t i = 1; i <= n; ++i) {
    current.record(data[i], got[i], old[i], approx);
    previous.record(data[i], old[i], got[i], approx);
  }
  std::cout << "shape=" << (batched ? "1x" : "") << rows << "x" << cols
            << " tanh=" << approx << " selected=" << plan.provider_id()
            << " fixed=" << original.provider_id() << " ws=" << ws.bytes
            << " x=-3 got=" << decode(got[1]) << " ref=" << reference(-3., approx) << '\n';
  current.print("cnnl vs old");
  previous.print("old vs cnnl");
  require(!current.wrong && !previous.wrong, "FP64 reference error");

  ctx.stream = second.value;
  std::reverse(data.begin() + 1, data.end() - 1);
  std::rotate(data.begin(), data.begin() + 1, data.end());
  baseline.put(data);
  input.put(guard);
  auto x2 = view(baseline, 0), y2 = view(input, 0);
  require(!plan.run_if_supported(ctx, {x2, x2}, {approx}) &&
          !plan.run_if_supported(ctx, {x2, y2}, {!approx}), "accepted alias or changed mode");
  std::cout << "second queue=" << ctx.stream << '\n';
  plan.run(ctx, {x2, y2});
  check(cnrtQueueSync(second.value));
  auto rebound = input.get<Word>();
  require(std::equal(rebound.begin(), rebound.begin() + n, got.rbegin() + 1) &&
          rebound[n] == guard[n] && rebound[n + 1] == guard[n + 1] &&
          baseline.get<Word>() == data, "rebound mismatch");
  std::cout << "rebind queue+addresses+data PASS\n";
  if (n < 1000000 || !batched) return;
  auto z2 = view(out, 0);
  auto time = [&](auto &p, const Tensor &dst) {
    const auto start = std::chrono::steady_clock::now();
    p.run(ctx, {x2, dst});
    check(cnrtQueueSync(second.value));
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
  };
  std::vector<double> a, b;
  for (int i = 0; i < 11; ++i) {
    double ta, tb;
    if (i % 2) { ta = time(original, z2); tb = time(plan, y2); }
    else { tb = time(plan, y2); ta = time(original, z2); }
    if (i >= 2) { a.push_back(ta); b.push_back(tb); }
  }
  std::sort(a.begin(), a.end());
  std::sort(b.begin(), b.end());
  std::cout << "plan.run+sync us warmup=2 n=9 old_med=" << a[4] << " cnnl_med=" << b[4]
            << " old_range=" << a.front() << "-" << a.back()
            << " cnnl_range=" << b.front() << "-" << b.back() << " ratio=" << a[4]/b[4] << '\n';
}

#ifdef INFINIOPS_LOCAL_PROVIDERS
// Exercise both the installed shared library and the target-local package.
// Keep tracing outside the executable so its ELF link map sees the real CNNL.
void embedded(const sdk::Registry &local, std::size_t rows, std::size_t cols, bool approx) {
  const auto &global = sdk::global_registry();
  const std::size_t n = rows * cols;
  Queue first, second;
  Context ctx(dev);
  ctx.stream = first.value;
  std::vector<Word> data(n + 2, 0x4351), guard(n + 2, 0x7fc0);
  std::mt19937 random(251227);
  std::normal_distribution<float> normal(0.f, 1.5f);
  for (std::size_t i = 1; i <= n; ++i) data[i] = rounded(normal(random));
  data[1] = rounded(-3.f);
  Buffer input(data.size() * 2), a(input.bytes), b(input.bytes);
  auto view = [&](Buffer &buf, int offset) {
    return Tensor(static_cast<Word *>(buf.data) + offset, {1, rows, cols}, bf, dev);
  };
  auto x = view(input, 1), y = view(a, 1), z = view(b, 1);
  auto installed = global.prepare<G>(ctx, {x, y}, {approx}, cnnl);
  auto attached = local.prepare<G>(ctx, {x, z}, {approx}, cnnl);
  require(installed.provider_id() == cnnl.provider_id && attached.provider_id() == cnnl.provider_id &&
          installed.workspace_size_in_bytes() == attached.workspace_size_in_bytes(),
          "inconsistent installed and local plans");
  Buffer ws(installed.workspace_size_in_bytes());
  ctx.workspace = ws.data;
  ctx.workspace_size_in_bytes = ws.bytes;
  for (int pass = 0; pass < 2; ++pass) {
    ctx.stream = pass ? second.value : first.value;
    if (pass) std::reverse(data.begin() + 1, data.end() - 1);
    input.put(data);
    a.put(guard);
    b.put(guard);
    auto src = view(input, 1);
    auto u = view(pass ? b : a, 1), v = view(pass ? a : b, 1);
    require(!attached.run_if_supported(ctx, {src, src}, {approx}) &&
            !attached.run_if_supported(ctx, {src, v}, {!approx}), "invalid rebind accepted");
    std::cout << "shape=1x" << rows << "x" << cols << " tanh=" << approx
              << " queue=" << ctx.stream << " pass=" << pass << " provider="
              << attached.provider_id() << " workspace=" << ws.bytes << '\n';
    // Single ordered queue also orders reuse of the caller-owned workspace.
    installed.run(ctx, {src, u});
    attached.run(ctx, {src, v});
    check(cnrtQueueSync(pass ? second.value : first.value));
    auto actual = a.get<Word>();
    require(actual == b.get<Word>() && actual.front() == guard.front() &&
            actual.back() == guard.back() && input.get<Word>() == data, "embedded mismatch or guard");
    Stats stats;
    for (std::size_t i = 1; i <= n; ++i)
      stats.record(data[i], actual[i], rounded(static_cast<float>(reference(decode(data[i]), approx))),
                   approx);
    stats.print("installed=attached vs rounded reference");
    require(!stats.wrong && !stats.nonfinite, "embedded FP64 error");
  }
}
#endif

} // namespace

int main(int argc, char **argv) try {
  std::cout << std::unitbuf;
  identify();
  const std::string mode = argc == 2 ? argv[1] : "";
#ifdef INFINIOPS_LOCAL_PROVIDERS
  if (mode == "--embedded") {
    sdk::Registry local;
    sdk::register_local_providers(local);
    local.freeze();
    for (bool approx : {false, true}) {
      embedded(local, 4096, 4304, approx);
      embedded(local, 316, 10240, approx);
      embedded(local, 17, 257, approx);
    }
    std::cout << "CNNL GELU embedded PASS\n";
    return 0;
  }
#endif
  require(argc <= 2 && (mode.empty() || mode == "--auto" || mode == "--standalone" ||
                        mode == "--trace"), "invalid test mode");
  const bool automatic = mode == "--auto" || mode == "--trace";
  for (bool approx : {false, true}) {
    bindings(approx, automatic, mode == "--standalone");
    if (mode == "--standalone") continue;
    if (mode == "--trace") {
      shape(4096, 4304, approx, false, automatic);
      continue;
    }
    domain(approx);
    shape(4096, 4304, approx, true, automatic);
    shape(4096, 4304, approx, false, automatic);
    shape(316, 10240, approx, true, automatic);
    shape(17, 257, approx, false, automatic);
  }
  std::cout << "CNNL GELU PASS\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
