#include <infini/ops/build_config.h>
#include <infini/ops/contracts/flash_attn_varlen_backward.h>
#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>

#if INFINIOPS_ENABLE_LEGACY
#error "This test requires the typed-only SDK"
#endif

namespace {
using namespace infini::ops;
using namespace verification::metax_fixture;
using Forward = contracts::FlashAttnVarlenFunc;
using Backward = contracts::FlashAttnVarlenBackward;
using Word = std::uint16_t;
constexpr bool saved_forward = EXPECT_D72_SAVED_FORWARD || EXPECT_D72_TRAINING;
constexpr std::size_t heads = 16, width = 72;
const Policy standalone{std::string("metax.mcflash.varlen_saved_d72:") + Forward::hash};
const Policy forward_policy = EXPECT_D72_SAVED_FORWARD ? standalone : Policy{};
constexpr Word one = 0x3f80, minus_one = 0xbf80;

float value(Word bits) {
  std::uint32_t word = std::uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &word, sizeof(f));
  return f;
}

template<class T> struct Array {
  static constexpr std::size_t pad = 128;
  std::vector<T> host;
  std::unique_ptr<void, decltype(&mcFree)> storage{nullptr, mcFree};
  explicit Array(std::size_t n) : host(n + 2 * pad, T(123)) {
    void *p = nullptr;
    check(mcMalloc(&p, host.size() * sizeof(T)));
    storage.reset(p);
  }
  T *data() const { return static_cast<T *>(storage.get()) + pad; }
  T &operator[](std::size_t i) { return host[pad + i]; }
  void upload() {
    check(mcMemcpy(storage.get(), host.data(), host.size() * sizeof(T), mcMemcpyHostToDevice));
  }
  void download(bool unchanged = false) {
    auto old = host;
    check(mcMemcpy(host.data(), storage.get(), host.size() * sizeof(T), mcMemcpyDeviceToHost));
    require(std::equal(host.begin(), host.begin() + pad, old.begin()) &&
            std::equal(host.end() - pad, host.end(), old.end() - pad), "guard modified");
    if (unchanged) require(host == old, "read tensor modified");
  }
};

struct Sample {
  std::size_t n;
  Array<Word> q, k, v, out, grad, dq, dk, dv;
  Array<float> lse;
  Array<std::int32_t> offsets{2};
  explicit Sample(std::size_t length)
      : n(length), q(size()), k(size()), v(size()), out(size()), grad(size()),
        dq(size()), dk(size()), dv(size()), lse(n * heads) {}
  std::size_t size() const { return n * heads * width; }

  void fill(bool reverse) {
    offsets[0] = 0;
    offsets[1] = static_cast<std::int32_t>(n);
    offsets.upload();
    // One nonzero coordinate per head, including the last BF16 lane.
    for (std::size_t i = 0; i < size(); ++i) {
      const auto h = i / width % heads;
      const auto t = i / (width * heads);
      const bool active = i % width == width - 1 - h;
      q[i] = grad[i] = active ? one : 0;
      k[i] = v[i] = active ? ((t + h + reverse) % 2 ? minus_one : one) : 0;
    }
    for (auto *a : {&q, &k, &v, &grad, &out, &dq, &dk, &dv}) a->upload();
    lse.upload();
  }

  Forward::Args args(Device dev) const {
    auto tensor = [&](const Array<Word> &a) {
      return Tensor(a.data(), {n, heads, width}, DataType::kBFloat16, dev);
    };
    Tensor cu(offsets.data(), {2}, DataType::kInt32, dev);
    return {tensor(q), tensor(k), tensor(v), cu, cu, tensor(out), {}, {},
            Tensor(lse.data(), {heads, n}, DataType::kFloat32, dev)};
  }

  Backward::Args gradients(const Forward::Args &a) const {
    auto tensor = [&](const Array<Word> &x) {
      return Tensor(x.data(), a.q.shape(), a.q.dtype(), a.q.device());
    };
    return {a.q, a.k, a.v, a.cu_seqlens_q, a.cu_seqlens_k, a.out, *a.softmax_lse,
            tensor(grad), tensor(dq), tensor(dk), tensor(dv)};
  }

  void verify(bool reverse, double scale) {
    for (auto *a : {&q, &k, &v, &grad}) a->download(true);
    offsets.download(true);
    out.download();
    if (saved_forward) lse.download();
    if (EXPECT_D72_TRAINING) {
      for (auto *a : {&dq, &dk, &dv}) a->download();
    }
    // Scores are +/-scale. Compute the output and complete VJP analytically,
    // without a quadratic reference or calls to the provider under test.
    for (std::size_t h = 0; h < heads; ++h) {
      const auto positive = (n + 1 - ((h + reverse) % 2)) / 2;
      const double plus = positive * std::exp(scale), minus = (n - positive) * std::exp(-scale);
      const double z = plus + minus, y = (plus - minus) / z;
      for (std::size_t t = 0; t < n; ++t) {
        const double sign = (t + h + reverse) % 2 ? -1. : 1.;
        const double p = std::exp(scale * sign) / z;
        if (saved_forward)
          require(std::abs(lse[h * n + t] - std::log(z)) < 1.e-5, "wrong FP32 LSE");
        for (std::size_t j = 0; j < width; ++j) {
          const auto i = (t * heads + h) * width + j;
          const bool on = j == width - 1 - h;
          auto compare = [&](Word got, double expected) {
            return on ? std::abs(value(got) - expected) <= 0.015 : value(got) == 0;
          };
          require(compare(out[i], y), "wrong output");
          if (EXPECT_D72_TRAINING) {
            require(compare(dq[i], scale * (1 - y * y)), "wrong dQ");
            require(compare(dk[i], scale * n * p * (sign - y)), "wrong dK");
            require(compare(dv[i], n * p), "wrong dV");
          }
        }
      }
    }
  }
};

template<class Fn> void reject(Fn run) {
  try { run(); } catch (const std::invalid_argument &) { return; }
  throw std::runtime_error("invalid binding accepted");
}

// One large probability per query. Rounding it to BF16 before the dot
// product gives dV=4.0 instead of 4.03125. Exercise both the nonempty
// queue and its reset, on an odd length and the last channel of each head.
void value_precision() {
  const auto &r = sdk::global_registry();
  Device device(Device::Type::kMetax, 0);
  Stream stream;
  Context ctx(device);
  ctx.stream = stream.value;
  constexpr int n = 129;
  Sample x(n);
  x.fill(false);
  auto a = x.args(device);
  auto g = x.gradients(a);
  auto f = r.prepare<Forward>(ctx, a, {n,n,0.125,false});
  auto b = r.prepare<Backward>(ctx, g, {n,n,0.125,false});
  ctx.workspace_size_in_bytes = std::max(f.workspace_size_in_bytes(), b.workspace_size_in_bytes());
  Array<unsigned char> scratch(ctx.workspace_size_in_bytes);
  ctx.workspace = scratch.data();
  scratch.upload();
  for (const bool peaked : {true, false}) {
    for (std::size_t i = 0; i < x.size(); ++i) {
      const bool last = (i % width == width - 1);
      x.q[i] = last ? one : 0;
      x.k[i] = last && peaked && i < heads * width ? 0x4100 : 0; // 8
      x.grad[i] = last ? 0x3fc0 : 0; // 1.5
      x.v[i] = 0;
    }
    for (auto *input : {&x.q, &x.k, &x.v, &x.grad}) input->upload();
    check(mcDeviceSynchronize());
    f.run(ctx, a);
    b.run(ctx, g);
    check(mcStreamSynchronize(stream.value));
    x.dv.download();
    const double denominator = n - 1 + std::exp(peaked ? 1. : 0.);
    for (std::size_t i = 0; i < x.size(); ++i) {
      const bool first = i < heads * width;
      const double p = std::exp(first && peaked ? 1. : 0.) / denominator;
      const double expected = i % width == width - 1 ? 1.5 * n * p : 0.;
      require(std::abs(value(x.dv[i]) - expected) <= 0.015, "premature BF16 probability rounding");
    }
  }
  scratch.download();
  std::cout << "PASS D72 value precision and workspace reuse\n";
}

void exceptional_rows() {
  Device device(Device::Type::kMetax, 0);
  Stream stream;
  Context ctx(device);
  ctx.stream = stream.value;
  constexpr int n = 128;
  Sample sample(n);
  sample.fill(false);
  sample.q[width - 1] = 0x7f80; // +inf against alternating signs
  sample.q[2 * width - 2] = 0x7fc0;
  sample.q.upload();
  const auto &r = sdk::global_registry();
  auto a = sample.args(device);
  auto g = sample.gradients(a);
  auto f = r.prepare<Forward>(ctx, a, {n,n}, forward_policy);
  std::optional<sdk::Plan<Backward>> b;
  if (EXPECT_D72_TRAINING) b.emplace(r.prepare<Backward>(ctx, g, {n,n}));
  ctx.workspace_size_in_bytes = std::max(f.workspace_size_in_bytes(), b ? b->workspace_size_in_bytes() : 0);
  Array<unsigned char> scratch(ctx.workspace_size_in_bytes);
  ctx.workspace = scratch.data();
  f.run(ctx, a);
  if (b) b->run(ctx, g);
  check(mcStreamSynchronize(stream.value));
  sample.lse.download();
  sample.out.download();
  if (b) sample.dv.download();
  require(sample.lse[0] == std::numeric_limits<float>::infinity(), "positive infinite LSE");
  require(std::isnan(sample.lse[n]), "NaN LSE");
  require(std::isfinite(sample.lse[1]), "unaffected LSE");
  for (std::size_t h = 0; h < 2; ++h) {
    for (std::size_t j = 0; j < width; ++j) {
      require(std::isnan(value(sample.out[h * width + j])), "undefined softmax");
      if (!b) continue;
      for (std::size_t row = 0; row < n; ++row)
        require(std::isnan(value(sample.dv[(row * heads + h) * width + j])), "undefined dV");
    }
  }
  std::cout << (b ? "PASS nonfinite LSE and gradients\n" : "PASS nonfinite LSE\n");
}

void run(std::int64_t n, std::optional<double> scale) {
  const auto &r = sdk::global_registry();
  Device device(Device::Type::kMetax, 0);
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.value;
  Sample x(n), y(n);
  const Forward::Attrs fa{n,n,scale,false};
  const Backward::Attrs ba{n,n,scale,false};
  auto initial = x.args(device);
  const auto grad = x.gradients(initial);
  // Other domain providers may still handle the backward contract.
  const Policy native{std::string("metax.mcflash.varlen_backward:") + Backward::hash};
  // Exercise the same unpinned pair probe as the bridge, with the generic
  // backward domain installed too. No implicit saved D72 without native VJP.
  require(bool(r.can_prepare<Forward>(ctx, initial, fa)) == EXPECT_D72_TRAINING,
          "unpaired saved forward leaked into the default route");
  require(bool(r.can_prepare<Forward>(ctx, initial, fa, standalone)) == EXPECT_D72_SAVED_FORWARD,
          "unexpected standalone saved forward");
  auto inference = initial;
  inference.softmax_lse.reset();
  require(bool(r.can_prepare<Forward>(ctx, inference, fa)), "D72 inference disappeared");
  require(!r.can_prepare<Forward>(ctx, inference, fa, standalone), "standalone accepted inference");
  if (!EXPECT_D72_TRAINING) reject([&]{ (void)r.prepare<Forward>(ctx, initial, fa); });
  require(bool(r.can_prepare<Backward>(ctx, grad, ba, native)) == EXPECT_D72_TRAINING, "unexpected backward");
  require(!r.can_prepare<Forward>(ctx, initial, {0,n,scale,false}, forward_policy), "zero length bound accepted");
  require(!r.can_prepare<Forward>(ctx, initial, {n,n,scale,true}, forward_policy), "causal training accepted");
  require(!r.can_prepare<Backward>(ctx, grad, {n,n,scale,false,{0,0}}, native), "window accepted");
  require(!r.can_prepare<Forward>(ctx, initial, {n,n,std::numeric_limits<double>::infinity(),false}, forward_policy),
          "infinite scale accepted");
  if (!saved_forward) initial.softmax_lse.reset();
  auto f = r.prepare<Forward>(ctx, initial, fa, forward_policy);
  if (EXPECT_D72_SAVED_FORWARD)
    require(f.provider_id() == standalone.provider_id, "wrong saved forward provider");
  std::optional<sdk::Plan<Backward>> b;
  if (EXPECT_D72_TRAINING) b.emplace(r.prepare<Backward>(ctx, grad, ba));
  if (b) require(b->provider_id() == native.provider_id, "unexpected backward provider");
  const auto fb = f.workspace_size_in_bytes(), bb = b ? b->workspace_size_in_bytes() : 0;
  require(fb <= std::size_t(n + 128) * heads * sizeof(float) + 512, "excess forward workspace");
  Array<unsigned char> scratch(std::max(fb, bb));
  scratch.upload();
  ctx.workspace = scratch.data();
  if (saved_forward && n == 129) {
    mcCtx_t primary{}, alternate{};
    check(mcCtxGetCurrent(&primary));
    check(mcCtxCreate(&alternate, 0, device.index()));
    {
      Stream stream;
      auto foreign = ctx;
      foreign.stream = stream.value;
      foreign.workspace_size_in_bytes = std::max(fb, bb);
      check(mcCtxSetCurrent(primary));
      require(!r.can_prepare<Forward>(foreign, initial, fa, forward_policy), "foreign forward stream");
      require(!r.can_prepare<Backward>(foreign, grad, ba, native), "foreign backward stream");
      reject([&]{ f.run(foreign, initial); });
      if (b) reject([&]{ b->run(foreign, grad); });
      check(mcCtxSetCurrent(alternate));
    }
    check(mcCtxDestroy(alternate));
    check(mcCtxSetCurrent(primary));
    check(mcGetLastError());
  }
  for (auto *sample : {&x, &y}) {
    bool reverse = sample == &y;
    ctx.stream = reverse ? second.value : first.value;
    sample->fill(reverse);
    auto a = sample->args(device);
    if (!saved_forward) a.softmax_lse.reset();
    ctx.workspace_size_in_bytes = fb;
    auto invalid = a;
    invalid.q.data() = nullptr;
    reject([&]{ f.run(ctx, invalid); });
    auto alias = a;
    alias.out.data() = a.q.data();
    reject([&]{ f.run(ctx, alias); });
    auto bad = ctx;
    bad.stream = nullptr;
    reject([&]{ f.run(bad, a); });
    bad = ctx;
    --bad.workspace_size_in_bytes;
    reject([&]{ f.run(bad, a); });
    if (saved_forward) {
      bad = ctx;
      bad.workspace = a.out.data();
      reject([&]{ f.run(bad, a); });
      auto shifted = a;
      shifted.q.data() = sample->q.data() + 1;
      reject([&]{ f.run(ctx, shifted); });
    }
    f.run(ctx, a);
    if (b) {
      ctx.workspace_size_in_bytes = bb;
      auto g = sample->gradients(a);
      auto wrong = g;
      wrong.dk.data() = g.dv.data();
      reject([&]{ b->run(ctx, wrong); });
      bad = ctx;
      bad.stream = nullptr;
      reject([&]{ b->run(bad, g); });
      b->run(ctx, g);
    }
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    scratch.download();
    sample->verify(reverse, scale.value_or(1./std::sqrt(double(width))));
  }
  std::cout << "PASS n=" << n << " " << f.provider_id() << " workspace=" << fb << "," << bb << '\n';
}
} // namespace

int main() try {
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  run(2, {});
  run(127, 0.25);
  run(129, {});
  run(4095, 0.125);
  run(4096, {});
  if (saved_forward) exceptional_rows();
  if (EXPECT_D72_TRAINING) value_precision();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
