// Compare typed Addmm against the two-plan fallback in the modern SDK.
#include "reference.h"

#include <infini/ops/contracts/add.h>
#include <infini/ops/contracts/addmm.h>
#include <infini/ops/contracts/gemm.h>

#include <chrono>
#include <string>

namespace {
using namespace infini::ops;
using namespace qkv_test;
using namespace infini::ops::contracts;
namespace rt = infini::rt::runtime;
using Clock = std::chrono::steady_clock;
constexpr auto bf = DataType::kBFloat16;
constexpr auto id = "hygon.dtk.addmm.qkv.bf16";
constexpr auto fp32 = "hygon.dtk.addmm.gemm_add.f32";

void require(bool ok, const std::string &msg) {
  if (!ok) throw std::runtime_error(msg);
}
void check(rt::Error error) {
  if (error != rt::kSuccess)
    throw std::runtime_error("InfiniRT error " + std::to_string(int(error)));
}

struct Buffer {
  Word *ptr = nullptr;
  explicit Buffer(std::size_t count) { check(rt::Malloc(&ptr, count * sizeof(Word))); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() { rt::Free(ptr); }
  void put(const std::vector<Word> &src) {
    check(rt::Memcpy(ptr, src.data(), src.size() * sizeof(Word), rt::kMemcpyHostToDevice));
  }
  void get(std::vector<Word> &dst) {
    check(rt::Memcpy(dst.data(), ptr, dst.size() * sizeof(Word), rt::kMemcpyDeviceToHost));
  }
};

double us(Clock::time_point start) {
  return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

constexpr int guard = 64;
constexpr Word poison = 0x7fc1;
using Words = std::vector<Word>;

void sync(const Context &ctx) {
  check(rt::StreamSynchronize(static_cast<rt::Stream>(ctx.stream)));
}

template<class A, class B>
void measure(std::size_t m, A baseline, B candidate, const Context &ctx) {
  const auto timed = [&](auto &submit) {
    const auto start = Clock::now();
    submit();
    sync(ctx);
    return us(start);
  };
  for (int i = 0; i < 8; ++i) {
    timed(baseline);
    timed(candidate);
  }
  constexpr int pairs = 128;
  double samples[pairs][2];
  for (int i = 0; i < pairs; ++i) {
    auto &a = samples[i][0];
    auto &b = samples[i][1];
    if ((i ^ (i >> 1)) & 1) {
      b = timed(candidate);
      a = timed(baseline);
    } else {
      a = timed(baseline);
      b = timed(candidate);
    }
  }
  for (int i = 0; i < pairs; ++i)
    std::cout << "PAIR," << m << ',' << i << ',' << samples[i][0] << ',' << samples[i][1] << '\n';
}

struct Inputs {
  Buffer x, w, b;
  Inputs() : x(max_rows * K + guard), w(N * K + guard), b(N + guard) {}
  void upload(const Words &lhs, const Words &rhs, const Words &bias) {
    x.put(lhs);
    w.put(rhs);
    b.put(bias);
  }
  void verify(const Words &lhs, const Words &rhs, const Words &bias) {
    const auto same = [](Buffer &buf, const Words &ref) {
      Words copy(ref.size());
      buf.get(copy);
      require(copy == ref, "input mutated");
    };
    same(x, lhs);
    same(w, rhs);
    same(b, bias);
  }
};

// Hand-calculated row-bias case, once through each installed default/domain.
void controls(const Context &ctx) {
  const auto &reg = sdk::global_registry();
  const auto dev = ctx.device;
  Buffer x(12), w(12), b(4), y(8);
  for (auto dtype : {DataType::kFloat32, bf}) {
    const auto encode = [dtype](std::initializer_list<float> values) {
      std::vector<Word> words;
      for (float v : values) {
        if (dtype == bf) words.push_back(rn(v));
        else {
          const auto offset = words.size();
          words.resize(offset + 2);
          std::memcpy(words.data() + offset, &v, sizeof(v));
        }
      }
      return words;
    };
    x.put(encode({1, 2, 3, 4, 5, 6}));
    w.put(encode({1, 0, 2, 0, 1, 3}));
    b.put(encode({10, -10}));
    auto actual = encode({-37, -37, -37, -37});
    y.put(actual);
    const Addmm::Args a{{b.ptr, {2}, dtype, dev}, {x.ptr, {2, 3}, dtype, dev},
                        {w.ptr, {3, 2}, dtype, dev, {1, 3}}, {y.ptr, {2, 2}, dtype, dev}};
    require(!reg.can_prepare<Addmm>(ctx, a, {}, {id}), "small call intercepted");
    auto plan = reg.prepare<Addmm>(ctx, a, {});
    require(plan.provider_id() == (dtype == bf ? "hygon_dtk.hygon.linear_algebra.addmm.strided" : fp32),
            "small Addmm changed provider");
    plan.run(ctx, a);
    check(rt::StreamSynchronize(static_cast<rt::Stream>(ctx.stream)));
    y.get(actual);
    require(actual == encode({17, 1, 26, 13}), "small Addmm regression");
    std::cerr << "PASS small " << plan.provider_id() << '\n';
  }
}

void run(const Context &ctx, const Context &second, const Fixture &ref,
         const sdk::Registry &original) {
  const auto &reg = sdk::global_registry();
  const auto dev = ctx.device;
  require(reg.default_id<Addmm>(dev.type()) == fp32, "unexpected Addmm default");
  controls(ctx);
  Inputs main, other;
  main.upload(ref.x, ref.w, ref.bias);
  Buffer scratch(max_rows * N + 2 * guard), base(max_rows * N + 2 * guard),
      cand(max_rows * N + 2 * guard);
  int failures = 0;
  for (std::size_t m : {256, 396, 748, 192, 193, 255, 257, 395, 397, 747, 749, 768, 769,
                        64, 65, 128, 280, 288, 320, 440, 560}) {
    const bool target = m == 256 || m == 396 || m == 748;
    auto args = [&](Inputs &data, Buffer &result) -> Addmm::Args {
      return {{data.b.ptr, {N}, bf, dev}, {data.x.ptr, {m, K}, bf, dev},
              {data.w.ptr, {K, N}, bf, dev, {1, K}}, {result.ptr + guard, {m, N}, bf, dev}};
    };
    const auto a = args(main, cand);
    require(bool(reg.can_prepare<Addmm>(ctx, a, {})) == target, "unexpected automatic selection");
    require(!reg.can_prepare<Addmm>(ctx, a, {}, {fp32}), "pinned FP32 provider changed");
    require(bool(reg.can_prepare<Addmm>(ctx, a, {}, {id})) == target, "wrong QKV domain");
    const Tensor product(scratch.ptr + guard, {m, N}, bf, dev);
    const Gemm::Args g{a.input, a.other, product};
    const Add::Args d{product, a.bias, args(main, base).out};
    Gemm::Attrs attrs;
    attrs.allow_reduced_precision_reduction = true;
    if (!original.can_prepare<Gemm>(ctx, g, attrs)) attrs.allow_reduced_precision_reduction = false;
    auto gemm = original.prepare<Gemm>(ctx, g, attrs);
    auto add = original.prepare<Add>(ctx, d, {});
    require(gemm.provider_id() == std::string("pilot.hygon.gemm.0:") + Gemm::hash &&
            add.provider_id() == std::string("pilot.hygon.add.0:") + Add::hash, "wrong fallback");
    std::cout << "ROUTE," << m << ',' << gemm.provider_id() << '+' << add.provider_id()
              << ',' << (target ? id : "fallback") << std::endl;
    const auto baseline = [&] { gemm.run(ctx, g); add.run(ctx, d); };
    Words blank(m * N + 2 * guard, poison), left(blank), right(blank);
    const auto fetch = [&](Buffer &buf, Words &values) {
      buf.get(values);
      for (std::size_t i = 0; i < guard; ++i)
        require(values[i] == poison && values[values.size() - 1 - i] == poison, "guard changed");
    };
    const auto oracle = [&](Buffer &buf) {
      fetch(buf, left);
      require(std::equal(left.begin() + guard, left.end() - guard, ref.staged.begin()),
              "integer reference failed at M=" + std::to_string(m));
    };
    base.put(blank);
    cand.put(blank);
    scratch.put(blank);
    baseline();
    sync(ctx);
    oracle(base);
    fetch(scratch, right);
    if (!target) {
      const Add::Args sum{product, a.bias, a.out};
      auto ctrl_gemm = reg.prepare<Gemm>(ctx, g, attrs);
      auto ctrl_add = reg.prepare<Add>(ctx, sum, {});
      require(ctrl_gemm.provider_id() == gemm.provider_id() &&
              ctrl_add.provider_id() == add.provider_id(), "fallback provider changed");
      measure(m, baseline, [&] { ctrl_gemm.run(ctx, g); ctrl_add.run(ctx, sum); }, ctx);
      oracle(cand);
      oracle(base);
      main.verify(ref.x, ref.w, ref.bias);
      continue;
    }
    auto plan = reg.prepare<Addmm>(ctx, a, {});
    require(plan.provider_id() == id && !plan.workspace_size_in_bytes(), "wrong QKV plan");
    for (auto attr : {Addmm::Attrs{0, 1}, Addmm::Attrs{1, 0}, Addmm::Attrs{2, 1},
                      Addmm::Attrs{1, -1}, Addmm::Attrs{1, 1, true}})
      require(!reg.can_prepare<Addmm>(ctx, a, attr, {id}) &&
              !plan.run_if_supported(ctx, a, attr), "wrong attributes accepted");
    auto changed = a;
    changed.input.data() = main.x.ptr + 1;
    require(!plan.run_if_supported(ctx, changed, {}), "misaligned input");
    changed.input.data() = main.x.ptr;
    changed.other.data() = main.w.ptr + 1;
    require(!plan.run_if_supported(ctx, changed, {}), "misaligned weight");
    changed.other.data() = main.w.ptr;
    changed.out.data() = cand.ptr + guard + 1;
    require(!plan.run_if_supported(ctx, changed, {}), "misaligned output");
    changed.out.data() = cand.ptr + guard;
    changed.bias.data() = reinterpret_cast<char *>(main.b.ptr) + 1;
    require(!plan.run_if_supported(ctx, changed, {}), "misaligned bias");
    const Tensor normal(main.w.ptr, {K, N}, bf, dev);
    const Tensor scalar(main.b.ptr, {1}, bf, dev);
    require(!reg.can_prepare<Addmm>(ctx, {a.bias, a.input, normal, a.out}, {}) &&
            !reg.can_prepare<Addmm>(ctx, {scalar, a.input, a.other, a.out}, {}),
            "unsupported layout intercepted");
    for (auto *p : {main.x.ptr, main.w.ptr + 8, main.b.ptr}) {
      auto alias = a;
      alias.out.data() = p;
      require(!plan.run_if_supported(ctx, alias, {}), "output alias");
    }
    const auto candidate = [&] { plan.run(ctx, a); };
    candidate();
    sync(ctx);
    oracle(cand);
    measure(m, baseline, candidate, ctx);
    oracle(base);
    oracle(cand);
    main.verify(ref.x, ref.w, ref.bias);
    std::size_t diffs = 0;
    for (std::size_t i = 0; i < m * N; ++i) diffs += ref.staged[i] != ref.fused[i];
    std::cout << "EXACT," << m << ',' << m * N << ",old_diff," << diffs << std::endl;

    Words x(m * K), w(N * K), b(N);
    std::uint32_t state = 143926;
    const auto fill = [&](Words &values) {
      for (auto &v : values) {
        state = state * 1664525u + 1013904223u;
        v = Word((state & 0x8000) | ((116 + (state >> 20) % 23) << 7) | ((state >> 8) & 127));
      }
    };
    for (int trial = 0; trial < 5; ++trial) {
      if (trial != 1) {
        fill(x);
        fill(w);
        fill(b);
      } else {
        std::fill(x.begin(), x.end(), 0);
        std::fill(w.begin(), w.end(), 0);
        std::fill(b.begin(), b.end(), rn(-1));
        x[(m - 1) * K] = w[(N - 1) * K] = rn(1);
        x.back() = w.back() = rn(1.f / 16);
        const Word special[] = {0, 0x8000, 1, 0x8001, 0x7f80, 0xff80, 0x7fc1, 0xffc2, 0x7f7f, 0x0080, 0x7f81, 0xff81};
        for (int i = 0; i < 12; ++i) {
          x[i * K] = w[i * K] = b[i + 12] = special[i];
          x[(i + 12) * K] = w[(i + 12) * K] = rn(1);
        }
      }
      other.upload(x, w, b);
      base.put(blank);
      cand.put(blank);
      const auto rebound = args(other, base);
      gemm.run(second, {rebound.input, rebound.other, product});
      add.run(second, {product, rebound.bias, rebound.out});
      sync(second);
      fetch(base, left);
      scratch.put(blank);
      auto result = args(other, scratch);
      plan.run(second, result);
      sync(second);
      fetch(scratch, right);
      other.verify(x, w, b);
      std::size_t wrong = 0;
      for (std::size_t i = 0; i < m * N; ++i) {
        if (left[guard + i] == right[guard + i]) continue;
        if (++wrong <= 4)
          std::cout << "DIFF," << m << ',' << trial << ',' << i / N << ',' << i % N << ','
                    << left[guard + i] << ',' << right[guard + i] << '\n';
      }
      if (trial == 1) require(right[guard + m * N - 1] == 0, "tie cancellation");
      std::cout << "REBIND," << m << ',' << trial << ',' << wrong << std::endl;
      failures += wrong != 0;
    }
  }
  require(!failures, "bit mismatch");
}
} // namespace

int main() try {
  infini::rt::set_runtime_device_type(Device::Type::kHygon);
  int count = 0;
  check(rt::GetDeviceCount(&count));
  require(count == 1, "expected one visible Hygon device");
  check(rt::SetDevice(0));
  rt::Stream first{}, second{};
  check(rt::StreamCreate(&first));
  check(rt::StreamCreate(&second));
  Context a(Device(Device::Type::kHygon, 0)), b(a.device);
  a.stream = first;
  b.stream = second;
  run(a, b, Fixture{}, sdk::global_registry());
  check(rt::StreamDestroy(first));
  check(rt::StreamDestroy(second));
  std::cout << "PASS" << std::endl;
} catch (const std::exception &e) {
  std::cerr << "FAIL " << e.what() << std::endl;
  return 1;
}
