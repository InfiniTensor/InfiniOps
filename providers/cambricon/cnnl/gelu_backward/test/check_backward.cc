#include "device.h"
#include <infini/ops/contracts/gelu_backward.h>
#include <cnnl.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <limits>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using G = contracts::GeluBackward;
using Word = std::uint16_t;
const Policy cnnl{"cambricon.cnnl.gelu_backward.high_precision"};
const Policy bang{"cambricon.bang.gelu_backward"};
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
  require(dladdr(reinterpret_cast<void *>(cnnlActivationBackward), &info), "resolve CNNL");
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

double derivative(double x, bool tanh_mode) {
  if (!std::isfinite(x)) return std::numeric_limits<double>::quiet_NaN();
  const double k = std::sqrt(2. / std::acos(-1.));
  if (!tanh_mode)
    return 0.5 * (std::erfc(-x / std::sqrt(2.)) + k * x * std::exp(-0.5 * x * x));
  const double t = std::tanh(k * (x + 0.044715 * x * x * x));
  return 0.5 * ((1. + t) + x * (1. - t * t) * k * (1. + 3. * 0.044715 * x * x));
}

bool close(double y, double expected, double g, bool reduced) {
  if (std::isnan(expected)) return std::isnan(y);
  if (!std::isfinite(expected)) return y == expected;
  // Half a BF16 step at the bottom of its subnormal range; otherwise
  // allow one rounding plus the FP32 error scaled by the upstream gradient.
  const double floor = reduced ? 0x1p-134 : 0x1p-150;
  return std::isfinite(y) && std::abs(y - expected) <=
      floor + 2.e-6 * std::abs(g) + (reduced ? .004 : 2.e-6) * std::abs(expected);
}

void domain(bool approx) {
  Queue q;
  Context ctx(dev);
  ctx.stream = q.value;
  const auto &reg = sdk::global_registry();
  constexpr Word grads[] = {0x3f80, 0xbf49, 0, 0x8000, 1, 0x807f, 0x0080, 0x80ff};
  constexpr std::size_t n = 65536 * std::size(grads);
  std::vector<Word> x(n), dy(n);
  std::vector<float> xf(n), gf(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = Word(i);
    dy[i] = grads[i >> 16];
    xf[i] = decode(x[i]);
    gf[i] = decode(dy[i]);
  }
  Buffer input(n * 2), grad(n * 2), out(n * 2), fp(n * 4), fg(n * 4), result(n * 4);
  input.put(x);
  grad.put(dy);
  fp.put(xf);
  fg.put(gf);
  auto view = [&](Buffer &b) {
    return Tensor(b.data, {n}, b.bytes == n * 2 ? bf : DataType::kFloat32, dev);
  };
  G::Args a{view(grad), view(input), view(out)}, b{view(fg), view(fp), view(result)};
  auto p = reg.prepare<G>(ctx, a, {approx}, cnnl);
  auto f = reg.prepare<G>(ctx, b, {approx}, cnnl);
  Buffer ws(std::max(p.workspace_size_in_bytes(), f.workspace_size_in_bytes()));
  ctx.workspace = ws.data;
  ctx.workspace_size_in_bytes = ws.bytes;
  p.run(ctx, a);
  f.run(ctx, b);
  check(cnrtQueueSync(q.value));
  const auto y = out.get<Word>();
  const auto z = result.get<float>();
  std::size_t diff = 0, bf_bad = 0, fp_bad = 0;
  for (std::size_t i = 0; i < n; ++i) {
    double ref = gf[i] * derivative(xf[i], approx);
    if (!close(decode(y[i]), ref, gf[i], true)) ++bf_bad;
    if (!close(z[i], ref, gf[i], false)) ++fp_bad;
    if (std::isnan(z[i]) ? !std::isnan(decode(y[i])) : rounded(z[i]) != y[i]) {
      if (diff++ < 3)
        std::cout << "mismatch x=" << xf[i] << " grad=" << gf[i] << " y=" << decode(y[i])
                  << " FP32=" << z[i] << '\n';
    }
  }
  std::cout << "domain n=" << n << " tanh=" << approx << " bf16_vs_fp32=" << diff
            << " bf_bad=" << bf_bad << " fp_bad=" << fp_bad << std::endl;
  require(!diff && !bf_bad && !fp_bad, "domain check");
  require(input.get<Word>() == x && grad.get<Word>() == dy, "input modified");
}

template<class F> void reject(F f) {
  try { f(); } catch (const std::invalid_argument &) { return; }
  throw std::runtime_error("invalid binding accepted");
}

// Exact, short-tail inputs from suites/activation/gelu_backward.json.
template<class T>
void reference_case(DataType type, bool approx, std::vector<T> x,
                    std::vector<T> dy, const std::vector<T> &expected) {
  Queue q;
  Context ctx(dev);
  ctx.stream = q.value;
  Buffer input(sizeof(T) * x.size()), grad(input.bytes), out(input.bytes);
  input.put(x);
  grad.put(dy);
  std::vector<T> zero(x.size());
  out.put(zero);
  auto tensor = [&](Buffer &b) { return Tensor(b.data, {x.size()}, type, dev); };
  const G::Args a{tensor(grad), tensor(input), tensor(out)};
  const auto &reg = sdk::global_registry();
  auto plan = reg.prepare<G>(ctx, a, {approx}, cnnl);
  Buffer scratch(plan.workspace_size_in_bytes());
  ctx.workspace = scratch.data;
  ctx.workspace_size_in_bytes = scratch.bytes;
  plan.run(ctx, a);
  check(cnrtQueueSync(q.value));
  require(out.get<T>() == expected && grad.get<T>() == dy && input.get<T>() == x,
          "shared GELU backward case");
}

void reference_cases() {
  reference_case<float>(DataType::kFloat32, false, {0}, {2}, {1});
  reference_case<float>(DataType::kFloat32, true, {-1.e20f, 1.e20f}, {1, 1}, {0, 1});
  reference_case<Word>(bf, true, {rounded(-1.e20f), rounded(1.e20f)},
                       {rounded(1.f), rounded(1.f)}, {0, rounded(1.f)});
  Queue q;
  Context ctx(dev);
  ctx.stream = q.value;
  Buffer grad(4), input(8), out(8);
  std::vector<float> seed{-5, -5}, x{0, 1};
  std::vector<Word> dy{0x3c00, 0xbc00};
  grad.put(dy);
  input.put(x);
  out.put(seed);
  G::Args a{Tensor(grad.data, {2}, DataType::kFloat16, dev),
            Tensor(input.data, {2}, DataType::kFloat32, dev),
            Tensor(out.data, {2}, DataType::kFloat32, dev)};
  require(!G::validate(ctx, a, {false}, true), "mixed types passed contract");
  reject([&] { sdk::global_registry().prepare<G>(ctx, a, {false}, cnnl); });
  require(out.get<float>() == seed, "mixed types wrote output");
  std::cout << "shared cases PASS positive=3 negative=1\n";
}

void bindings(bool approx, bool automatic, bool standalone) {
  const auto &reg = sdk::global_registry();
  Queue q, other;
  Context ctx(dev);
  ctx.stream = q.value;
  constexpr std::size_t n = 4096;
  std::vector<Word> words(n + 128, rounded(1.f)), x(n + 128, rounded(-3.f)), guard(n + 128, 0x421a);
  Buffer input(2 * x.size()), grad(input.bytes), out(input.bytes);
  auto view = [&](Buffer &b, std::size_t off, int step = 128) {
    return Tensor(static_cast<Word *>(b.data) + off, {32, 128}, bf, dev, {step, 1});
  };
  G::Args a{view(grad, 1), view(input, 1), view(out, 1)};
  const auto &g = a.grad_output, &v = a.input, &y = a.grad_input;
  auto supported = [&](G::Args args) { return reg.can_prepare<G>(ctx, args, {approx}, cnnl).supported; };
  Context missing(dev);
  Tensor half(input.data, {32, 128}, DataType::kFloat16, dev);
  Tensor half_out(out.data, {32, 128}, DataType::kFloat16, dev);
  Tensor huge(nullptr, {std::size_t(1) << 30}, bf, dev);
  require(!reg.can_prepare<G>(missing, a, {approx}, cnnl) && !supported({g, v, v}) &&
          !supported({g, v, view(grad, 2)}) && !supported({g, view(input, 0, 130), y}) &&
          !supported({view(grad, 0, 130), v, y}) && !supported({g, v, view(out, 0, 130)}) &&
          !supported({half, half, half_out}) && !supported({half, v, y}) &&
          !supported({huge, huge, huge}) && supported({v, v, y}), "qualification");
  Tensor empty(nullptr, {3, 0}, bf, dev);
  auto noop = reg.prepare<G>(ctx, {empty, empty, empty}, {approx}, cnnl);
  require(!noop.workspace_size_in_bytes(), "empty workspace");
  noop.run(ctx, {empty, empty, empty});
  auto p = reg.prepare<G>(ctx, a, {approx}, cnnl);
  require(!p.capture_safe(), "unexpected graph support");
  reject([&] { p.run(ctx, a, {!approx}); });
  reject([&] { p.run(missing, a); });
  reject([&] { p.run(ctx, {g, v, view(input, 2)}); });
  reject([&] { p.run(ctx, {view(grad, 0, 130), v, y}); });
  const auto bytes = p.workspace_size_in_bytes();
  Buffer scratch(bytes + 256);
  if (bytes) {
    reject([&] { p.run(ctx, a); });
    auto bad = ctx;
    bad.workspace = scratch.data;
    bad.workspace_size_in_bytes = bytes - 1;
    reject([&] { p.run(bad, a); });
    bad.workspace_size_in_bytes = bytes;
    for (void *ptr : {input.data, grad.data, out.data, static_cast<void *>(static_cast<char *>(scratch.data) + 2)}) {
      bad.workspace = ptr;
      reject([&] { p.run(bad, a); });
    }
  }
  ctx.workspace = scratch.data;
  ctx.workspace_size_in_bytes = bytes;
  for (int offset : {1, 2}) {
    if (offset == 2) ctx.stream = other.value;
    std::fill(x.begin(), x.end(), rounded(-3.f));
    std::fill(words.begin(), words.end(), rounded(1.f));
    x[offset] = rounded(-1.e20f);
    x[offset + 1] = rounded(1.e20f);
    x[offset + 2] = 0;
    words[offset + 2] = rounded(2.f);
    input.put(x);
    grad.put(words);
    out.put(guard);
    std::cout << "expected_queue=" << ctx.stream << " tanh=" << approx << std::endl;
    p.run(ctx, {view(grad, offset), view(input, offset), view(out, offset)});
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    auto result = out.get<Word>();
    require(decode(result[offset]) == 0 && decode(result[offset + 1]) == 1 &&
            decode(result[offset + 2]) == 1, "shared saturated or zero gradient");
    for (std::size_t i = 0; i < result.size(); ++i) {
      if (i < std::size_t(offset) || i >= n + offset) require(result[i] == guard[i], "overrun");
      else require(close(decode(result[i]), decode(words[i]) * derivative(decode(x[i]), approx),
                         decode(words[i]), true), "rebound output");
    }
    require(grad.get<Word>() == words && input.get<Word>() == x, "binding inputs");
  }
  if (standalone) {
    require(!reg.can_prepare<G>(ctx, a, {approx}), "variant became primary");
    return;
  }
  for (std::size_t count : {1048575u, 1048576u}) {
    auto spec = [&](Buffer &buf) { return Tensor(buf.data, {count}, bf, dev); };
    Buffer aa(count * 2), bb(aa.bytes), cc(aa.bytes);
    G::Args large{spec(aa), spec(bb), spec(cc)};
    const bool use_cnnl = automatic && count >= 1048576;
    for (auto use : {sdk::Use::Immediate, sdk::Use::Cached, sdk::Use::Retained})
      require(reg.prepare_for<G>(ctx, large, {approx}, use).provider_id() ==
                  (use_cnnl ? cnnl : bang).provider_id, "unexpected selector");
    require(reg.prepare_fixed<G>(ctx, large, {approx}).provider_id() == bang.provider_id,
            "fixed default changed");
    require(!reg.try_automatic<G>(ctx, large, {approx}, sdk::Use::Retained, true),
            "capture selected non-capturable implementation");
  }
  std::fill(x.begin(), x.end(), 0);
  for (std::size_t i = 0; i < words.size(); ++i) words[i] = rounded(2.f * (i % 17));
  input.put(x);
  grad.put(words);
  out.put(guard);
  const G::Args strided{view(grad, 0, 130), v, y};
  auto padded = reg.prepare<G>(ctx, strided, {approx});
  require(padded.provider_id() != cnnl.provider_id, "pitched fallback");
  padded.run(ctx, strided);
  check(cnrtQueueSync(other.value));
  for (std::size_t i = 0; i < n; ++i)
    guard[i + 1] = rounded(0.5f * decode(words[i / 128 * 130 + i % 128]));
  require(grad.get<Word>() == words && input.get<Word>() == x && out.get<Word>() == guard,
          "pitched fallback data or padding");
  std::cout << "bindings PASS fallback=" << padded.provider_id() << " auto=" << automatic << '\n';
}
} // namespace

int main(int argc, char **argv) try {
  identify();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  std::string mode = argc == 2 ? argv[1] : "";
  if (mode != "--trace") reference_cases();
  for (bool approx : {false, true}) {
    bindings(approx, mode == "--auto" || mode == "--trace", mode == "--standalone");
    if (mode != "--trace") domain(approx);
  }
  std::cout << "CNNL GELU backward PASS\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
