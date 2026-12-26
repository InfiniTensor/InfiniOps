#include <infini/ops/contracts/sum.h>
#include "../ascend_common/device_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Sum = contracts::Sum;
using Words = std::vector<uint32_t>;
constexpr auto fp32 = DataType::kFloat32;
constexpr size_t guard = 64;

uint32_t bits(float value) {
  uint32_t word;
  std::memcpy(&word, &value, sizeof(word));
  return word;
}

bool nan_word(uint32_t word) {
  return (word & 0x7fffffffU) > 0x7f800000U;
}

Tensor view(const Buffer<uint32_t> &buf, Device device, Tensor::Shape shape, size_t offset) {
  auto tensor = buf.view(device, shape, fp32);
  tensor.data() = static_cast<uint32_t *>(tensor.data()) + offset;
  return tensor;
}

// The norm bridge issues the tail before the dense 64-row prefix at each
// level. Test both spans of the same allocation, including the excluded tail.
void level(const Context &ctx, const Context &other, size_t length) {
  const auto stream = static_cast<rt::Stream>(ctx.stream);
  const size_t rows = std::min<size_t>(64, length);
  const size_t columns = length / rows;
  const size_t prefix = rows * columns;
  Words host(guard + length + guard, 0xdeadbeef);
  Words second(host);
  for (size_t i = 0; i < length; ++i) {
    const auto x = (i * 17 + i / columns) % 31;
    // Small integer squares keep every intermediate exactly representable.
    host[guard + i] = bits(float(x * x));
    second[1 + i] = bits(float(1 + i % 7));
  }
  Buffer<uint32_t> a(stream, host), b(stream, second);
  auto reduce = [&](size_t start, size_t r, size_t c) {
    Words initial(guard + c + guard, 0xdeadbeef);
    Buffer<uint32_t> y(stream, initial), z(stream, initial);
    Sum::Args first{view(a, ctx.device, {r, c}, guard + start), view(y, ctx.device, {c}, guard)};
    Sum::Args next{view(b, ctx.device, {r, c}, 1 + start), view(z, ctx.device, {c}, 1)};
    const Sum::Attrs attrs{std::vector<int64_t>{0}, false};
    auto plan = functional::prepare_sum_args(ctx, first, attrs);
    require(plan.provider_id() == std::string("ascend.aclnn.sum:") + Sum::hash, "unexpected Sum provider");
    require(!plan.workspace_size_in_bytes(), "dense Sum staged its input");
    plan.run(ctx, first);
    check(rt::StreamSynchronize(stream), "finish first Sum");
    bool rejected = false;
    try {
      plan.run(other, {next.input, view(b, ctx.device, {c}, start + r * c)});
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "last-element overlap accepted");
    plan.run(other, next);
    check(rt::StreamSynchronize(static_cast<rt::Stream>(other.stream)), "finish rebound Sum");
    auto expected = initial, rebound = initial;
    for (size_t j = 0; j < c; ++j) {
      size_t total = 0, total2 = 0;
      for (size_t k = 0; k < r; ++k) {
        const size_t i = start + k * c + j;
        const size_t x = (i * 17 + i / columns) % 31;
        total += x * x;
        total2 += 1 + i % 7;
      }
      expected[guard + j] = bits(float(total));
      rebound[1 + j] = bits(float(total2));
    }
    y.compare(expected);
    z.compare(rebound);
    std::cout << "PASS " << length << " offset=" << start << " shape=" << r << 'x' << c
              << " provider=" << plan.provider_id() << std::endl;
  };
  if (prefix != length) reduce(prefix, length - prefix, 1);
  reduce(0, rows, columns);
  a.compare(host);
  b.compare(second);
}

void exceptional(const Context &ctx) {
  const auto stream = static_cast<rt::Stream>(ctx.stream);
  Words host(65, bits(0.f)), initial(3, 0xdeadbeef);
  Buffer<uint32_t> x(stream, host), y(stream, initial);
  Sum::Args args{view(x, ctx.device, {63, 1}, 1), view(y, ctx.device, {1}, 1)};
  auto plan = functional::prepare_sum_args(ctx, args, {std::vector<int64_t>{-2}, false});
  for (float value : {INFINITY, -INFINITY, NAN, -0.f, 0x1p-90f}) {
    host[63] = bits(value);
    check(rt::MemcpyAsync(const_cast<void *>(args.input.data()), host.data() + 1, 63 * sizeof(uint32_t),
                          rt::kMemcpyHostToDevice, stream), "upload special tail");
    plan.run(ctx, args);
    auto actual = y.read();
    require(actual.front() == initial.front() && actual.back() == initial.back(), "tail overrun");
    require(std::isnan(value) ? nan_word(actual[1]) : actual[1] == bits(0.f + value),
            "wrong special tail");
    x.compare(host);
  }
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "usage: ascend_gradient_sum ISOLATED_DEVICE_INDEX");
  Context ctx(select_device(std::stoi(argv[1]))), other(ctx.device);
  Stream first, second;
  ctx.stream = first.value;
  other.stream = second.value;
  for (size_t n : {1, 63, 64, 65, 127, 4161, 4096, 262148, 16777472, 16777473})
    level(ctx, other, n);
  exceptional(ctx);
  std::cout << "GRADIENT_SUM_OK\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << "FAIL " << e.what() << std::endl;
  return 1;
}
