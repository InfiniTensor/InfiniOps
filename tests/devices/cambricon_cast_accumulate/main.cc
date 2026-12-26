#include "device.h"
#include <infini/ops/contracts/cast_accumulate.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Acc = contracts::CastAccumulate;
using Word = std::uint16_t;

float decode(Word x, DataType type) {
  if (type == DataType::kBFloat16) {
    const std::uint32_t bits = std::uint32_t(x) << 16;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }
  const int exponent = (x >> 10) & 31, fraction = x & 1023;
  const int sign = (x & 0x8000) ? -1 : 1;
  if (exponent == 31)
    return fraction ? std::numeric_limits<float>::quiet_NaN()
                    : sign * std::numeric_limits<float>::infinity();
  return sign * std::ldexp(float(fraction + (exponent ? 1024 : 0)), exponent ? exponent - 25 : -24);
}

void verify(Context ctx, Queue &other, std::size_t n, DataType type, int step = 1) {
  const std::size_t words = n * step + 4;
  Buffer x(words * sizeof(Word)), y(words * sizeof(float));
  auto args = [&](std::size_t offset) -> Acc::Args {
    return {Tensor(static_cast<Word *>(x.data) + offset, {n}, type, ctx.device, {step}),
            Tensor(static_cast<float *>(y.data) + offset, {n}, DataType::kFloat32, ctx.device, {step})};
  };
  auto &reg = sdk::global_registry();
  auto plan = reg.prepare<Acc>(ctx, args(1), {});
  require(plan.workspace_size_in_bytes() == 0, "unexpected workspace");
  for (unsigned offset : {1, 2}) {
    if (offset == 2) ctx.stream = other.value;
    std::vector<Word> input(words, 0x1234);
    std::vector<float> initial(words, 17.0f), expected(initial);
    for (std::size_t i = 0; i < n; ++i) {
      const auto j = i * step + offset;
      // Enumerate all bit patterns, then change the accumulator and input on rebinding.
      input[j] = Word(i + (offset - 1) * 79 + (i >> 16) * 31);
      const float value = decode(input[j], type);
      initial[j] = i < 65536 ? 0.0f : (i & 1 ? -value : 1.00000011920928955078125f);
      if (i == 1 && n == 3) {
        input[j] = 0;
        initial[j] = -0.0f;
      }
      expected[j] = float(double(initial[j]) + double(decode(input[j], type)));
    }
    x.put(input);
    y.put(initial);
    const auto bound = args(offset);
    if (n > 1) {
      Tensor alias(static_cast<Word *>(y.data) + offset * 2 + 1, {n}, type, ctx.device, {step});
      require(!reg.can_prepare<Acc>(ctx, {alias, bound.out}, {}), "accepted overlap");
      bool rejected = false;
      try {
        plan.run(ctx, {alias, bound.out});
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "accepted overlapping rebind");
    }
    plan.run(ctx, bound);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(input == x.get<Word>(), "modified input");
    const auto actual = y.get<float>();
    for (std::size_t j = 0; j < words; ++j) {
      if (std::isnan(expected[j]) && std::isnan(actual[j])) continue;
      if (std::memcmp(&expected[j], &actual[j], sizeof(float)) != 0)
        throw std::runtime_error("FP64 reference or guard mismatch at " + std::to_string(j));
    }
  }
  std::cout << "PASS " << plan.provider_id() << " bf16=" << (type == DataType::kBFloat16)
            << " n=" << n << " step=" << step << '\n';
}
} // namespace

int main() try {
  require(std::getenv("INFINIOPS_TEST_CAMBRICON_PCI"), "set the approved physical PCI address");
  use_isolated_card();
  char pci[64]{};
  check(cnrtDeviceGetPCIBusId(pci, sizeof(pci), 0));
  std::cout << "CNRT visible=1 logical0=" << pci << std::endl;
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue first, second;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = first.value;
  for (auto type : {DataType::kBFloat16, DataType::kFloat16}) {
    for (int n : {0, 1, 3, 63, 64, 65, 1152, 16383, 16384, 16385, 524287, 524288, 524289, 1048577})
      verify(ctx, second, n, type);
    verify(ctx, second, 4097, type, 2);
  }
  verify(ctx, second, 4194305, DataType::kBFloat16);
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
