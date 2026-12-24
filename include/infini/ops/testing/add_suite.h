#pragma once
#include <infini/ops/contracts/add.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace infini::ops::testing {
inline void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
inline void equal_values(const std::vector<float> &actual,
                         const std::vector<float> &expected) {
  require(actual.size() == expected.size(), "output length changed");
  for (std::size_t i = 0; i < expected.size(); ++i)
    require(std::isfinite(actual[i]) &&
                std::abs(actual[i] - expected[i]) < 1e-6f,
            "independent Add golden mismatch");
}
inline Tensor tensor(std::vector<float> &values, Tensor::Shape shape,
                     Tensor::Strides strides) {
  return Tensor(values.data(), std::move(shape), DataType::kFloat32,
                Device(Device::Type::kCpu), std::move(strides));
}
// Shared suite has fixed independent expectations and read-only input checks.
// Every assembled provider runs all cases, with no skip/unsupported success.
inline std::size_t run_add_suite(const sdk::Registry &registry,
                                 const std::string &provider) {
  Context ctx(Device(Device::Type::kCpu));
  const Policy policy{provider};
  std::size_t cases = 0;
  {
    std::vector<float> a{1, -2, 3}, b{4, 5, -6}, out(3, -99);
    const auto before_a = a, before_b = b;
    auto av = tensor(a, {3}, {1}), bv = tensor(b, {3}, {1}),
         ov = tensor(out, {3}, {1});
    auto plan =
        registry.prepare<contracts::Add>(ctx, {av, bv, ov}, {2.0}, policy);
    plan.call(ctx, {av, bv, ov});
    equal_values(out, {9, 8, -9});
    require(a == before_a && b == before_b, "Add mutated an input");
    ++cases;
  }
  {
    // Different input/output strides, row broadcasting, untouched padding.
    std::vector<float> a{1, 2, 3, 91, 4, 5, 6, 92}, b{10, 20, 30}, out(9, -7);
    const auto before_a = a, before_b = b;
    auto av = tensor(a, {2, 3}, {4, 1}), bv = tensor(b, {3}, {1});
    auto ov = tensor(out, {2, 3}, {5, 1});
    auto plan =
        registry.prepare<contracts::Add>(ctx, {av, bv, ov}, {-0.5}, policy);
    plan.call(ctx, {av, bv, ov});
    equal_values(out, {-4, -8, -12, -7, -7, -1, -5, -9, -7});
    require(a == before_a && b == before_b, "strided Add mutated an input");
    ++cases;
  }
  {
    // Rank-zero input broadcasts to a transposed output.
    std::vector<float> a{2}, b{1, 2, 3, 4}, out(4, -9);
    auto av = tensor(a, {}, {}), bv = tensor(b, {2, 2}, {2, 1});
    auto ov = tensor(out, {2, 2}, {1, 2});
    auto plan =
        registry.prepare<contracts::Add>(ctx, {av, bv, ov}, {3}, policy);
    plan.call(ctx, {av, bv, ov});
    equal_values(out, {5, 11, 8, 14});
    equal_values(a, {2});
    equal_values(b, {1, 2, 3, 4});
    ++cases;
  }
  {
    // An empty broadcast result must never dereference null storage.
    Tensor a(nullptr, Tensor::Shape{0, 3}, DataType::kFloat32, ctx.device);
    Tensor b(nullptr, Tensor::Shape{1, 3}, DataType::kFloat32, ctx.device);
    std::vector<float> bdata{1, 2, 3};
    b.data() = bdata.data();
    Tensor out(nullptr, Tensor::Shape{0, 3}, DataType::kFloat32, ctx.device);
    auto plan = registry.prepare<contracts::Add>(ctx, {a, b, out}, {}, policy);
    plan.call(ctx, {a, b, out});
    ++cases;
  }
  // Add limits the range of integer alpha. Floating-point scales follow
  // the provider's computation precision.
  for (double alpha : {1e100, -1e100}) {
    std::int32_t a = 7, b = 0, out = 81;
    Tensor av(&a, {1}, DataType::kInt32, ctx.device);
    Tensor bv(&b, {1}, DataType::kInt32, ctx.device);
    Tensor ov(&out, {1}, DataType::kInt32, ctx.device);
    require(!registry.can_prepare<contracts::Add>(ctx, {av, bv, ov}, {alpha}, policy),
            "out-of-range alpha accepted by query");
    bool rejected = false;
    try {
      registry.prepare<contracts::Add>(ctx, {av, bv, ov}, {alpha}, policy);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "out-of-range alpha accepted by prepare");
    require(out == 81 && a == 7 && b == 0, "rejected integer Add mutated storage");
  }
  std::cout << "provider=" << provider << " shared_cases=" << cases
            << " shared_negative_cases=2\n";
  return cases;
}
} // namespace infini::ops::testing
