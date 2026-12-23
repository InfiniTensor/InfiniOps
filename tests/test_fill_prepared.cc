#include <infini/ops/contracts/fill.h>
#include <infini/ops/testing/runner.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

#ifndef INFINIOPS_TEST_SESSION_FACTORY
#define INFINIOPS_TEST_SESSION_FACTORY make_cpu_session
#endif

namespace infini::ops::testing {
std::unique_ptr<Session> INFINIOPS_TEST_SESSION_FACTORY(int);
}

namespace {
using namespace infini::ops;
using Contract = contracts::Fill;

void check(bool success, const char *message) {
  if (!success)
    throw std::runtime_error(message);
}

void check_rebinding(testing::Session &session, const Policy &policy) {
  constexpr std::array<std::int64_t, 6> initial{-37, -37, -37, -37, -37, -37};
  constexpr std::array<std::int64_t, 6> expected{
      16777217, 16777217, -37, 16777217, 16777217, -37};
  auto first = session.allocate(sizeof(initial));
  auto second = session.allocate(sizeof(initial));
  session.upload(first.get(), initial.data(), sizeof(initial));
  session.upload(second.get(), initial.data(), sizeof(initial));
  session.synchronize();
  const Tensor out(first.get(), {2, 2}, DataType::kInt64, session.device(), {3, 1});
  const Tensor rebound(second.get(), {2, 2}, DataType::kInt64, session.device(), {3, 1});
  const auto ctx = session.context();
  Contract::Attrs attrs{16777217};
  auto plan = functional::prepare_fill(ctx, out, attrs, policy);
  std::cout << "provider " << plan.provider_id() << '\n';
  plan.run(ctx, {out}, attrs);
  session.synchronize();
  attrs.value = 4;
  bool rejected = false;
  try {
    plan.run(ctx, {rebound}, attrs);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  check(rejected, "Fill accepted a changed finite prepared attribute");
  std::array<std::int64_t, 6> actual{};
  session.download(actual.data(), second.get(), sizeof(actual));
  session.synchronize();
  check(actual == initial, "Fill wrote the output of a rejected call");

  plan.run(ctx, {rebound});
  session.synchronize();
  session.download(actual.data(), second.get(), sizeof(actual));
  session.synchronize();
  check(actual == expected, "Fill rebound result or padding differs");
  session.download(actual.data(), first.get(), sizeof(actual));
  session.synchronize();
  check(actual == expected, "Fill initial result or padding differs");

  auto &registry = sdk::global_registry();
  for (auto value : {0x1p63, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()})
    check(!registry.can_prepare<Contract>(ctx, {out}, {value}, policy),
          "Fill accepted an out-of-domain integer scalar");
}

void check_floating_attributes(testing::Session &session, const Policy &policy) {
  auto memory = session.allocate(sizeof(double));
  const Tensor out(memory.get(), {}, DataType::kFloat64, session.device());
  const auto ctx = session.context();
  for (double value : {0.0, -0.0, std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
    Contract::Attrs attrs{value};
    auto plan = functional::prepare_fill(ctx, out, attrs, policy);
    if (value == 0.0) {
      check(!plan.run_if_supported(ctx, {out}, {-value}),
            "Fill accepted the opposite sign of zero");
      bool rejected = false;
      try {
        plan.run(ctx, {out}, {-value});
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      check(rejected, "Fill strict run accepted the opposite sign of zero");
    }
    check(plan.run_if_supported(ctx, {out}, attrs), "Fill rejected its original bit pattern");
    plan.run(ctx, {out}, attrs);
    attrs.value = 1.0;
    plan.run(ctx, {out});
    session.synchronize();
    double actual = 1.0;
    session.download(&actual, memory.get(), sizeof(actual));
    session.synchronize();
    check(std::isnan(value) ? std::isnan(actual)
                            : actual == value && std::signbit(actual) == std::signbit(value),
          "Fill did not write the prepared floating scalar");
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc > 3)
      throw std::invalid_argument("usage: test_fill_prepared [device-index [provider-id]]");
    const auto session = infini::ops::testing::INFINIOPS_TEST_SESSION_FACTORY(
        argc > 1 ? std::stoi(argv[1]) : 0);
    const infini::ops::Policy policy{argc > 2 ? argv[2] : ""};
    check_rebinding(*session, policy);
    check_floating_attributes(*session, policy);
    std::cout << "PASS Fill prepared rebinding and floating attributes\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
