#include <infini/ops/contracts/qk_rms_rope.h>
#include "../metax_device_fixture.h"
#include <infini/ops/build_config.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#if INFINIOPS_ENABLE_LEGACY
#error "Use a next-only SDK"
#endif

namespace infini::ops::verification {
void register_qk(sdk::Registry &, bool);
}

namespace {
using namespace infini::ops;
using namespace verification::metax_fixture;
using Op = contracts::QkRmsRope;
using Word = std::uint16_t;
using Size = std::size_t;
using Stride = Tensor::Stride;
constexpr auto bf = DataType::kBFloat16;
constexpr Size d = 256;
constexpr float eps = 1.e-6f;

Word pack(float x) {
  if (std::isnan(x)) return 0x7fc0;
  std::uint32_t u;
  std::memcpy(&u, &x, 4);
  return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}

float value(Word w) {
  std::uint32_t u = std::uint32_t(w) << 16;
  float x;
  std::memcpy(&x, &u, 4);
  return x;
}

template<class T> struct Storage {
  std::vector<T> expected;
  std::unique_ptr<void, decltype(&mcFree)> ptr{nullptr, mcFree};

  explicit Storage(Size count) : expected(count + 12, T(97)) {
    void *p = nullptr;
    check(mcMalloc(&p, bytes()));
    ptr.reset(p);
  }

  Size bytes() const { return expected.size() * sizeof(T); }
  T *at(Size shift) const { return static_cast<T *>(ptr.get()) + shift; }
  void upload() const {
    check(mcMemcpy(ptr.get(), expected.data(), bytes(), mcMemcpyHostToDevice));
  }
  void verify() const {
    std::vector<T> actual(expected.size());
    check(mcMemcpy(actual.data(), ptr.get(), bytes(), mcMemcpyDeviceToHost));
    for (Size i = 0; i < expected.size(); ++i) {
      if (!std::memcmp(&actual[i], &expected[i], sizeof(T))) continue;
      if (std::isnan(expected[i]) && std::isnan(actual[i])) continue;
      std::cerr << "index " << i << " expected " << expected[i] << " actual " << actual[i] << '\n';
      throw std::runtime_error("unexpected value or modified padding");
    }
  }
};

void fill(Storage<Word> &v, unsigned seed) {
  for (auto &w : v.expected) {
    seed = seed * 1664525u + 1013904223u;
    w = pack((int(seed >> 16) - 32768) / 23117.f);
  }
}

struct Heads {
  Size n, h, pitch;
  Storage<Word> x, weight, out;
  Storage<float> stat;

  Heads(Size tokens, Size heads, Size stride, Size shift, unsigned seed, bool special)
      : n(tokens), h(heads), pitch(stride), x(n * h * pitch), weight(d),
        out(n * h * d), stat(n * h) {
    fill(x, seed);
    fill(weight, seed + 11);
    if (special) {
      const Word cases[]{0x8000, 0, 0x7f80, 0xff80, 0x7fc1, 0x7f7f, 1, 0x8080};
      for (Size i = 0; i < 8; ++i) x.expected[shift + i * pitch] = cases[i];
      weight.expected[shift + 8] = 0x7f80;
      weight.expected[shift + 9] = 0x7fc1;
    }
    x.upload();
    weight.upload();
    out.upload();
    stat.upload();
  }

  Tensor input(Device dev, Size off) const {
    return Tensor(x.at(off), {n, h, d}, bf, dev, {Stride(h * pitch), Stride(pitch), 1});
  }
  Tensor result(Device dev, Size off) const {
    return Tensor(out.at(off), {n, h, d}, bf, dev, {Stride(d), Stride(n * d), 1});
  }
  Tensor inverse(Device dev, Size off) const {
    return Tensor(stat.at(off), {n, h}, DataType::kFloat32, dev, {1, Stride(n)});
  }

  void verify(const Storage<Word> &c, const Storage<Word> &s, Size off, Size width, bool offset) {
    x.verify();
    weight.verify();
    Size witnesses = 0;
    for (Size row = 0; row < n * h; ++row) {
      float sum[d], a[d];
      auto read = [&](Size i) { return value(x.expected[off + row * pitch + i]); };
      for (Size i = 0; i < d; ++i) sum[i] = read(i) * read(i);
      for (Size delta = d / 2; delta; delta /= 2)
        for (Size i = 0; i < delta; ++i) sum[i] += sum[i + delta];
      const float r = 1.f / std::sqrt(sum[0] / d + eps);
      const Size token = row / h, dst = (row % h) * n + token;
      stat.expected[off + dst] = r;
      for (Size i = 0; i < d; ++i) {
        const float w = value(weight.expected[off + i]), u = read(i) * r;
        a[i] = value(pack(offset ? u * (1.f + w) : value(pack(u)) * w));
      }
      for (Size i = 0; i < d; ++i) {
        Word y = pack(a[i]);
        if (i < width) {
          const Size pos = off + token * width + i;
          const float partner = i < width / 2 ? -a[i + width / 2] : a[i - width / 2];
          const float p = a[i] * value(c.expected[pos]), q = partner * value(s.expected[pos]);
          y = pack(value(pack(p)) + value(pack(q)));
          witnesses += y != pack(p + q);
        }
        out.expected[off + dst * d + i] = y;
      }
    }
    stat.verify();
    out.verify();
    std::cout << " skipped-rounding differences=" << witnesses;
  }
};

void test(const sdk::Registry &registry, Size n, Size width, int mode, bool special) {
  const Device dev(Device::Type::kMetax, 0);
  Stream first, second;
  Context ctx(dev);
  std::optional<sdk::Plan<Op>> plan;
  for (Size off : {0, 1}) {
    ctx.stream = off ? second.value : first.value;
    Heads q(n, 8, 257, off, 123 + off, special), k(n, 4, d, off, 981 + off, special);
    Storage<Word> c(n * width), s(n * width);
    fill(c, 53 + off);
    fill(s, 79 + off);
    if (special) {
      c.expected[off] = 0xff80;
      s.expected[off + 1] = 0x7fc0;
    }
    c.upload();
    s.upload();
    const Op::Args a{q.input(dev, off), k.input(dev, off),
                     Tensor(q.weight.at(off), {d}, bf, dev), Tensor(k.weight.at(off), {d}, bf, dev),
                     Tensor(c.at(off), {n, width}, bf, dev), Tensor(s.at(off), {n, width}, bf, dev),
                     q.result(dev, off), k.result(dev, off), q.inverse(dev, off), k.inverse(dev, off)};
    const Op::Attrs v{eps, mode, width == d && !mode ? 0 : std::int64_t(width)};
    if (!plan) plan.emplace(registry.prepare<Op>(ctx, a, v));
    require(!plan->workspace_size_in_bytes(), "unexpected scratch");
    for (const auto &bad : {Op::Attrs{eps, mode, 1}, Op::Attrs{eps, mode, 258},
                            Op::Attrs{eps, 2, 0}, Op::Attrs{0, mode, 0},
                            Op::Attrs{std::numeric_limits<float>::infinity(), mode, 0}})
      require(!registry.can_prepare<Op>(ctx, a, bad), "accepted invalid attributes");
    auto reject = [&](const Op::Args &alias) {
      require(!registry.can_prepare<Op>(ctx, alias, v), "accepted alias in prepare");
      bool rejected = false;
      try {
        plan->call(ctx, alias);
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "accepted alias on rebind");
    };
    const Tensor partial(q.x.at(off + 1), {n, 8, d}, bf, dev, {Stride(d), Stride(n * d), 1});
    const Tensor overlap(q.out.at(off), {n, 4, d}, bf, dev, {Stride(d), Stride(n * d), 1});
    const Tensor saved(q.stat.at(off), {n, 4}, DataType::kFloat32, dev, {1, Stride(n)});
    reject({a.q, a.k, a.wq, a.wk, a.cos, a.sin, partial, a.ko, a.rq, a.rk});
    reject({a.q, a.k, a.wq, a.wk, a.cos, a.sin, a.qo, overlap, a.rq, a.rk});
    reject({a.q, a.k, a.wq, a.wk, a.cos, a.sin, a.qo, a.ko, a.rq, saved});
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    q.out.verify();
    k.out.verify();
    q.stat.verify();
    k.stat.verify();

    plan->call(ctx, a);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    std::cout << plan->provider_id() << " T=" << n << " R=" << width << " mode=" << mode
              << " offset=" << off << " special=" << special;
    c.verify();
    s.verify();
    q.verify(c, s, off, width, mode);
    k.verify(c, s, off, width, mode);
    std::cout << " PASS\n";
  }
}
} // namespace

int main() try {
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  for (bool fused : {false, true}) {
    sdk::Registry registry;
    verification::register_qk(registry, fused);
    registry.freeze();
    for (int mode : {0, 1}) {
      test(registry, 316, d, mode, false);
      test(registry, 3, d, mode, true);
      test(registry, 17, 62, mode, false);
      test(registry, 1, 2, mode, false);
    }
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
