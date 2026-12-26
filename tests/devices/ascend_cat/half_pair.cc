#include <infini/ops/contracts/cat.h>
#include "../ascend_common/device_fixture.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Cat = contracts::Cat;
using Word = std::uint16_t;
constexpr auto dtype = DataType::kBFloat16;

std::vector<Word> pattern(std::size_t count, unsigned seed) {
  std::vector<Word> values(count);
  // Odd multiplier visits every BF16 encoding including both zeros, NaNs,
  // infinities and subnormals in each 65536-element cycle.
  for (std::size_t i = 0; i < count; ++i)
    values[i] = static_cast<Word>(31 * i + seed);
  return values;
}

struct Frame {
  std::size_t offset;
  std::vector<Word> left, right, expected;
  Buffer<Word> a, b, y;

  Frame(const Context &ctx, std::size_t rows, std::size_t pad, unsigned seed)
      : offset(pad), left(pattern(rows * 128 + pad + 32, seed)),
        right(pattern(rows * 256 + pad + 32, seed + 19)),
        expected(right.size(), 0x5a5a),
        a(ctx.stream, left), b(ctx.stream, right), y(ctx.stream, expected) {}

  Cat::Args bind(Device d, std::size_t tokens, bool transposed) {
    auto ptr = [&](const Buffer<Word> &buf) {
      return static_cast<Word *>(buf.view(d, {1}, dtype).data()) + offset;
    };
    const Tensor::Shape shape{1, 4, tokens, 128};
    const auto t = static_cast<Tensor::Stride>(tokens);
    const Tensor::Strides strides{1024 * t, transposed ? 256 : 256 * t,
                                  transposed ? 1024 : 256, 1};
    for (std::size_t i = 0; i < 4 * tokens; ++i) {
      const auto from = offset + (i / tokens) * strides[1] + (i % tokens) * strides[2];
      for (std::size_t j = 0; j < 128; ++j) {
        expected[offset + i * 256 + j] = left[offset + i * 128 + j];
        expected[offset + i * 256 + j + 128] = right[from + j];
      }
    }
    return {{Tensor(ptr(a), shape, dtype, d), Tensor(ptr(b), shape, dtype, d, strides)},
            Tensor(ptr(y), {1, 4, tokens, 256}, dtype, d)};
  }

  void verify() const {
    a.compare(left);
    b.compare(right);
    y.compare(expected);
  }
};

void check_pair(Device d, std::size_t t, bool transposed, bool expect_vendor) {
  Stream s1, s2;
  Context x(d), y(d);
  x.stream = s1.value;
  y.stream = s2.value;
  Frame a(x, 4 * t, 0, 143), b(y, 4 * t, 1, 891), c(x, 4 * t, 3, 717);
  const auto first = a.bind(d, t, transposed);
  const auto next = b.bind(d, t, transposed);
  const auto last = c.bind(d, t, transposed);
  auto &reg = sdk::global_registry();
  const Policy vendor{std::string("pilot.ascend.cat.0:") + Cat::hash};
  require(bool(reg.can_prepare<Cat>(x, first, {-1}, vendor)) == expect_vendor,
          "unexpected ACLNN Cat eligibility");
  require(!reg.can_prepare<Cat>(Context(d), first, {-1}), "missing stream accepted");
  require(!reg.can_prepare<Cat>(x, first, {-5}), "invalid axis accepted");
  const Tensor broadcast(nullptr, first.inputs[1].shape(), dtype, d, Tensor::Strides{0, 0, 0, 1});
  require(!reg.can_prepare<Cat>(x, {{first.inputs[0], broadcast}, first.out}, {-1}, vendor),
          "unexpected ACLNN broadcast eligibility");
  auto plan = reg.prepare<Cat>(x, first, {transposed ? 3 : -1});
  require(!plan.capture_safe(), "unexpected capture support");
  plan.run(x, first);
  a.verify();
  plan.run(y, next);
  b.verify();
  plan.run(x, last);
  c.verify();
  auto v = next.inputs[1];
  Tensor alias(static_cast<Word *>(v.data()) + 1, next.out.shape(), dtype, d);
  require(!reg.can_prepare<Cat>(y, {next.inputs, alias}, {-1}), "partial output alias");
  auto reject = [&](const Cat::Args &bad) {
    try {
      plan.run(y, bad);
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("accepted invalid rebind");
  };
  reject({next.inputs, alias});
  auto left = next.inputs[0];
  reject({next.inputs, Tensor(left.data(), next.out.shape(), dtype, d)});
  reject({{left, Tensor(v.data(), v.shape(), dtype, d)}, next.out});
  reject({{v, next.inputs[0]}, next.out});
  reject({{next.inputs[0]}, next.out});
  plan.run(y, next);
  b.verify();
  a.verify();
  c.verify();
  std::cout << "PASS half pair " << t << " transposed=" << transposed << std::endl;
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "pass device index and expected route (runtime or aclnn)");
    const std::string route = argv[2];
    require(route == "runtime" || route == "aclnn", "invalid expected route");
    auto d = select_device(std::stoi(argv[1]));
    for (auto t : {256, 316, 344, 511, 512})
      for (bool transposed : {false, true})
        check_pair(d, t, transposed, route == "aclnn");
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
