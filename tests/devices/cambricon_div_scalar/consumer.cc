#include "device.h"
#include <infini/ops/contracts/div_scalar.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Div = contracts::DivScalar;
using Word = std::uint32_t;

template <class T, class U> T bits(U value) {
  static_assert(sizeof(T) == sizeof(U));
  T result;
  std::memcpy(&result, &value, sizeof(result));
  return result;
}

void exercise(Context ctx, Queue &other, std::size_t rows, std::size_t width, float divisor) {
  const auto n = rows * width;
  const auto bytes = (n + 8) * sizeof(float);
  Buffer x(bytes), y(bytes);
  auto tensor = [&](Buffer &buf, unsigned offset) {
    return Tensor(static_cast<float *>(buf.data) + offset, {1, rows, width},
                  DataType::kFloat32, ctx.device);
  };
  const auto &reg = sdk::global_registry();
  auto plan = reg.prepare<Div>(ctx, {tensor(x, 0), tensor(y, 0)}, {divisor});
  require(plan.provider_id() == std::string("cambricon.bang.div_scalar:") + Div::hash,
          "unexpected provider");
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");
  constexpr Word edge[] = {0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x00800000,
                           0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000,
                           0x7fc12345, 0xff812345, 0x40a00000, 0xc0a00000};
  for (unsigned off : {0, 1}) {
    if (off) ctx.stream = other.value;
    Div::Args args{tensor(x, off), tensor(y, 3 * off)};
    for (unsigned shift : {0, 1}) {
      Div::Args bad{args.input, tensor(x, off + shift)};
      require(!reg.can_prepare<Div>(ctx, bad, {divisor}), "accepted alias");
      bool rejected = false;
      try {
        plan.run(ctx, bad);
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "accepted overlapping rebind");
    }
    std::vector<Word> input(n + 8, 0xcccccccc), expected(n + 8, 0xdeadbeef);
    y.put(expected);
    for (std::size_t i = 0; i < n; ++i) {
      // Repeated values model a materialized last-axis broadcast on the first queue.
      const Word k = off ? i + 17 : i / width;
      const Word raw = k % 31 < std::size(edge) ? edge[k % 31] : k * 2654435761u;
      input[i + off] = raw;
      const float quotient = bits<float>(raw) / divisor;
      expected[i + 3 * off] = bits<Word>(quotient);
    }
    x.put(input);
    plan.run(ctx, args);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(input == x.get<Word>(), "modified input");
    const auto got = y.get<Word>();
    for (std::size_t j = 0; j < got.size(); ++j) {
      if (expected[j] == got[j]) continue;
      if (j >= 3 * off && j < n + 3 * off && std::isnan(bits<float>(expected[j])) &&
          std::isnan(bits<float>(got[j]))) continue;
      throw std::runtime_error("FP32 division or guard mismatch at " + std::to_string(j) +
                               " expected " + std::to_string(expected[j]) +
                               " got " + std::to_string(got[j]));
    }
  }
  std::cout << "PASS " << plan.provider_id() << " n=" << n << " divisor=" << divisor << std::endl;
}

void unsupported(const Context &ctx) {
  Buffer x(256), y(256);
  const auto &reg = sdk::global_registry();
  for (auto dt : {DataType::kFloat32, DataType::kBFloat16}) {
    Div::Args args{Tensor(x.data, {8, 8}, dt, ctx.device), Tensor(y.data, {8, 8}, dt, ctx.device)};
    if (dt == DataType::kBFloat16)
      require(!reg.can_prepare<Div>(ctx, args, {3.}), "BF16 must be promoted before division");
    for (double d : {0., -0., 1e-100, 1e100, std::numeric_limits<double>::infinity(),
                     std::numeric_limits<double>::quiet_NaN()})
      require(!reg.can_prepare<Div>(ctx, args, {d}), "accepted invalid divisor");
  }
}
} // namespace

int main() try {
  require(std::getenv("INFINIOPS_TEST_CAMBRICON_PCI"), "set the approved physical PCI address");
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue first, second;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = first.value;
  unsupported(ctx);
  for (auto n : {63, 64, 65, 4095, 4096, 4097, 262145})
    for (float d : {3.f, -128.f, 255.f}) exercise(ctx, second, n, 1, d);
  exercise(ctx, second, 577, 1024, 1024.f);
  exercise(ctx, second, 640, 4096, 4096.f);
  exercise(ctx, second, 673, 4096, 4096.f);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
