#include "session.h"
#include <infini/ops/contracts/add.h>
#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/silu.h>
#include <infini/ops/contracts/fill.h>
#include <cmath>
#include <infini/ops/online.h>

#include <iostream>
#include <thread>

namespace {
using namespace infini::ops;
using C = contracts::Add;
void expect(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

int baseline_calls = 0, candidate_calls = 0;

template <bool Slow> struct TestAdd final : sdk::Implementation<C> {
  void execute(const Context &, const Args &a, const Attrs &v) override {
    if (Slow) {
      ++baseline_calls;
      std::this_thread::sleep_for(std::chrono::microseconds(150));
    } else {
      ++candidate_calls;
    }
    auto out = a.out;
    for (std::size_t i = 0; i < out.numel(); ++i)
      static_cast<float *>(out.data())[i] = static_cast<const float *>(a.input.data())[i] +
                                            v.alpha * static_cast<const float *>(a.other.data())[i];
  }
};

void check_policy(bool disabled) {
  sdk::online::Race race;
  const std::vector<std::string> ids{"unsupported", "wrong_layout", "best", "slower"};
  race.advance(ids.size(), false);
  race.advance(ids.size(), false);
  expect(!race.done && race.challenger == 2, "unsupported domains exhausted comparison budget");
  for (const auto candidate : sdk::online::Race::order)
    race.observe(candidate ? 7. : 10., ids);
  for (const auto candidate : sdk::online::Race::order)
    race.observe(candidate ? 9. : 10., ids);
  expect(race.done && race.winner == "best", "best eligible candidate lost");
  sdk::Registry r;
  const Context ctx(Device(Device::Type::kCpu, 0));
  auto primary = sdk::source::make_provider<TestAdd<true>>("test.primary");
  primary.device = ctx.device.type();
  r.add_primary(std::move(primary));
  sdk::online::install<TestAdd<false>>(r, C::key, C::hash, ctx.device.type(), "test.candidate");
  r.freeze();
  float x[4] = {1, 2, 3, 4}, y[4] = {4, 3, 2, 1}, z[4]{};
  auto run = [&](std::size_t n, double alpha, const Policy &p = {}) {
    auto view = [&](float *ptr) { return Tensor(ptr, {n}, DataType::kFloat32, ctx.device); };
    const C::Args a{view(x), view(y), view(z)};
    const int count = baseline_calls + candidate_calls;
    if (!r.invoke_online<C>(ctx, a, {alpha}, p))
      r.prepare_fixed<C>(ctx, a, {alpha}, p).call(ctx, a);
    expect(baseline_calls + candidate_calls == count + 1, "request replayed or lost");
    for (std::size_t i = 0; i < n; ++i)
      expect(z[i] == x[i] + y[i] * alpha, "bad output");
  };
  for (int i = 0; i < 20; ++i)
    run(4, 1);
  if (disabled) {
    expect(candidate_calls == 0, "disabled tuning still sampled");
    return;
  }
  expect(candidate_calls == 12 && baseline_calls == 8, "expected a single race followed by reuse");
  run(2, 1);
  run(4, 2);
  run(4, 1, {"test.primary"});
  expect(candidate_calls == 12, "shape, attributes or explicit provider ignored");
  r.clear_plan_cache();
  run(4, 1);
  expect(candidate_calls == 12, "stale epoch reused");
  sdk::online::budget().remaining = 0;
  for (int i = 0; i < 12; ++i)
    run(4, 1);
  expect(candidate_calls == 12, "budget exceeded");
  std::cout << "PASS single execution, winner reuse, shape, attrs, pin, epoch, budget\n";
}

template<class Op> void check_device(int index, bool disabled, std::size_t width) {
  expect(width && width <= 2048 && width % 2 == 0, "expected an even width in [2,2048]");
  baseline::RuntimeSession s(index);
  const std::size_t n = width * width;
  std::vector<float> x(n, 2), y(n, 3), z(n, -7);
  auto buffer = [&](const auto &data) {
    auto m = s.allocate(n * sizeof(float));
    s.upload(m.get(), data.data(), n * sizeof(float));
    return m;
  };
  auto a = buffer(x), b = buffer(y), out = buffer(z);
  auto view = [&](const auto &p) {
    return Tensor(p.get(), {width, width}, DataType::kFloat32, s.device());
  };
  const auto args = [&]() -> typename Op::Args {
    if constexpr (std::is_same_v<Op, contracts::Fill>) return {view(out)};
    else if constexpr (std::is_same_v<Op, contracts::Silu>) return {view(a), view(out)};
    else return {view(a), view(b), view(out)};
  }();
  auto valid = [](float v) {
    if constexpr (std::is_same_v<Op, contracts::Fill>) return v == 0 && !std::signbit(v);
    if constexpr (std::is_same_v<Op, contracts::Silu>) return std::abs(v - 1.76159415f) < 2e-6f;
    return v == (std::is_same_v<Op, contracts::Mul> ? 6.f : 5.f);
  };
  const auto &r = sdk::global_registry();
  auto ctx = s.context();
  auto invoke = [&] {
    if constexpr (std::is_same_v<Op, contracts::Mul>) functional::mul_args(ctx, args);
    else if constexpr (std::is_same_v<Op, contracts::Silu>) functional::silu_args(ctx, args);
    else if constexpr (std::is_same_v<Op, contracts::Fill>) functional::fill_args(ctx, args);
    else functional::add_args(ctx, args);
  };
  int observed = 0;
  // Only public calls warm the key. Observe the dispatch decision on the
  // subsequent request, then exercise completion and reuse on a real stream.
  for (int i = 0; i < 4; ++i) {
    invoke();
    s.synchronize();
  }
  for (int i = 0; i < 20; ++i) {
    if (r.invoke_online<Op>(ctx, args, {}, {}))
      ++observed;
    else
      r.prepare_fixed<Op>(ctx, args, {}, {}).call(ctx, args);
    s.download(z.data(), out.get(), n * sizeof(float));
    expect(std::all_of(z.begin(), z.end(), valid), "incorrect device result");
  }
  expect(disabled ? observed == 0 : (observed == 9 || observed == 20),
         "unexpected number of sampled calls");
  std::vector<double> samples;
  for (int batch = 0; batch < 11; ++batch) {
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 32; ++i)
      invoke();
    s.synchronize();
    samples.push_back(
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
        32);
  }
  s.download(z.data(), out.get(), n * sizeof(float));
  expect(std::all_of(z.begin(), z.end(), valid),
         "incorrect steady-state output");
  std::sort(samples.begin(), samples.end());
  std::cout << "PASS width=" << width << " online_dispatches=" << observed << " disabled=" << disabled
            << " p50_us=" << samples[5] << " p95_us=" << samples[10] << '\n';
}
} // namespace

int main(int argc, char **argv) try {
  const auto *env = std::getenv("INFINIOPS_ONLINE");
  bool disabled = env && std::string_view(env) == "0";
  if (argc == 1)
    check_policy(disabled);
  else {
    const auto index = std::stoi(argv[1]);
    const auto width = argc > 2 ? std::stoul(argv[2]) : 512;
    const std::string_view name = argc > 3 ? argv[3] : "add";
    std::cout << "ONLINE op=" << name << '\n';
    if (name == "mul") check_device<contracts::Mul>(index, disabled, width);
    else if (name == "silu") check_device<contracts::Silu>(index, disabled, width);
    else if (name == "fill") check_device<contracts::Fill>(index, disabled, width);
    else if (name == "add") check_device<contracts::Add>(index, disabled, width);
    else throw std::invalid_argument("unknown online test operator");
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
