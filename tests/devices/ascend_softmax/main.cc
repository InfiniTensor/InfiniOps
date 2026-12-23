#include <infini/ops/contracts/softmax.h>
#include "../ascend_common/device_fixture.h"
#ifdef INFINIOPS_TEST_LEGACY_SOFTMAX
#include <infini/ops.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;

void compare_float(const std::vector<float> &actual, const std::vector<float> &input,
                   int dim) {
  const unsigned groups = dim == 0 ? 4 : 2;
  const unsigned count = dim == 0 ? 2 : 4;
  const unsigned step = dim == 0 ? 4 : 1;
  for (unsigned g = 0; g < groups; ++g) {
    const auto start = dim == 0 ? g : g * count;
    double denominator = 0;
    for (unsigned i = 0; i < count; ++i)
      denominator += std::exp(double(input[start + i * step]));
    for (unsigned i = 0; i < count; ++i) {
      const auto idx = start + i * step;
      const auto expected = std::exp(double(input[idx])) / denominator;
      require(std::abs(actual[idx] - expected) < 3e-6,
              "Softmax differs from its mathematical reference");
    }
  }
}

void record(const std::vector<float> &values) {
  std::cout << "BITS";
  for (auto x : values) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    std::cout << ' ' << std::hex << bits << std::dec;
  }
  std::cout << '\n';
}

void modern(Device device, rt::Stream stream, int dim) {
  using Contract = contracts::Softmax;
  const std::vector<float> a{1, 0, -1, -3, 4, 4, 3, 1};
  const std::vector<float> b{2, 1, 0, -1, -1, -2, 1, 2};
  const std::vector<float> sentinel(8, -8);
  Buffer<float> first(stream, a), second(stream, b), out(stream, sentinel), next(stream, sentinel);
  auto x = first.view(device, {2, 4}, DataType::kFloat32);
  auto y = second.view(device, {2, 4}, DataType::kFloat32);
  auto u = out.view(device, {2, 4}, DataType::kFloat32);
  auto v = next.view(device, {2, 4}, DataType::kFloat32);
  Context context(device);
  context.stream = stream;
  const auto &registry = sdk::global_registry();
  require(registry.provider_ids<Contract>(device.type()) == std::vector<std::string>{
              std::string("pilot.ascend.softmax.0:") + Contract::hash},
          "Softmax provider identity changed");
  require(!registry.can_prepare<Contract>(Context(device), {x, u}, {dim}) &&
              !registry.can_prepare<Contract>(context, {x, x}, {dim}) &&
              !registry.can_prepare<Contract>(context, {x, u}, {-3}) &&
              !registry.can_prepare<Contract>(context,
                  {Tensor(x.data(), {2, 4}, x.dtype(), device, {1, 2}), u}, {dim}),
          "Softmax accepted an unsupported stream, alias, axis, or layout");
  auto plan = functional::prepare_softmax(context, x, u, {dim});
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "Softmax plan capabilities changed");
  plan.call(context, {x, u});
  compare_float(out.read(), a, dim);
  plan.call(context, {y, v});
  compare_float(next.read(), b, dim);
  bool rejected = false;
  try {
    plan.call(context, {second.view(device, {4, 2}, DataType::kFloat32),
                        next.view(device, {4, 2}, DataType::kFloat32)});
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "Softmax accepted a metadata change after preparation");
  compare_float(next.read(), b, dim);
  first.compare(a);
  second.compare(b);
  record(out.read());
  record(next.read());
}

#ifdef INFINIOPS_TEST_LEGACY_SOFTMAX
template <class Value>
void legacy(Device device, rt::Stream stream, DataType dtype, Value initial,
            Value answer, const std::string &mode) {
  std::vector<Value> first_input(8, initial), next_input(8, initial);
  const std::vector<Value> expected(8, answer);
  if constexpr (std::is_same_v<Value, float>) {
    const auto mask = -std::numeric_limits<float>::infinity();
    first_input = {1, mask, mask, mask, 4, 3, mask, mask};
    next_input = {1, 2, 2, mask, 4, 3, 2, 1};
  }
  Buffer<Value> first(stream, first_input), next(stream, next_input);
  auto x = first.view(device, {2, 4}, dtype);
  auto y = next.view(device, {2, 4}, dtype);
  const std::optional<DataType> output_type;
  constexpr int64_t axis = -1;
  Handle handle;
  handle.set_stream(stream);
  const auto config = Softmax::DefaultConfig(device.type());
  require(config.implementation_index() == 0 &&
              Softmax::CanMake(config, x, axis, output_type, x),
          "legacy in-place Softmax slot changed");
  if (mode == "legacy-call") {
    Softmax::Call(handle, config, x, axis, output_type, x);
    Softmax::Call(handle, config, y, axis, output_type, y);
  } else {
    auto plan = Softmax::Make(config, x, axis, output_type, x);
    require(!plan->capture_safe() && plan->workspace_size_in_bytes() == 0,
            "legacy Softmax plan capabilities changed");
    (*plan)(handle, x, axis, output_type, x);
    (*plan)(handle, y, axis, output_type, y);
  }
  if constexpr (std::is_same_v<Value, float>) {
    const auto first_result = first.read(), next_result = next.read();
    compare_float(first_result, first_input, axis);
    compare_float(next_result, next_input, axis);
    record(first_result);
    record(next_result);
  } else {
    first.compare(expected);
    next.compare(expected);
  }
}
#endif
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 4, "pass physical device, mode, and axis or dtype");
    const std::string mode = argv[2], value = argv[3];
    const auto device = select_device(std::stoi(argv[1]));
    Stream stream;
    if (mode == "modern") {
      require(value == "-1" || value == "0", "unknown modern axis");
      modern(device, stream.value, std::stoi(value));
    } else {
#ifdef INFINIOPS_TEST_LEGACY_SOFTMAX
      require(mode == "legacy-call" || mode == "legacy-plan", "unknown legacy mode");
      if (value == "fp32")
        legacy(device, stream.value, DataType::kFloat32, 1.0f, 0.25f, mode);
      else if (value == "fp16")
        legacy(device, stream.value, DataType::kFloat16, uint16_t{0x3c00}, uint16_t{0x3400}, mode);
      else if (value == "bf16")
        legacy(device, stream.value, DataType::kBFloat16, uint16_t{0x3f80}, uint16_t{0x3e80}, mode);
      else
        throw std::invalid_argument("unknown legacy dtype");
#else
      throw std::invalid_argument("legacy test requires the dual-interface SDK");
#endif
    }
    std::cout << "PASS ASCEND SOFTMAX " << mode << ' ' << value << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
