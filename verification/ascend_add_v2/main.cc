#include <infini/ops/build_config.h>
#include <infini/ops/contracts/add_v2.h>
#include <infini/ops/testing/binary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../ascend_common/device_fixture.h"

#include <cstdint>
#include <iostream>
#include <string_view>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Contract = contracts::AddV2;

struct TestContext {
  Context execution;
  bool legacy;
  bool mixed;
};

void run_case(const TestContext &test, const testing::BinaryCase &fixture, double alpha) {
  const auto &context = test.execution;
  Buffer<float> input(context.stream, fixture.input), other(context.stream, fixture.other);
  Buffer<float> output(context.stream, fixture.initial), rebound(context.stream, fixture.initial);
  const auto make_view = [&](const Buffer<float> &buffer, const Tensor::Shape &shape,
                             const Tensor::Strides &strides) {
    auto view = buffer.view(context.device, shape, DataType::kFloat32);
    return Tensor(view.data(), shape, view.dtype(), view.device(), testing::suite_strides(shape, strides));
  };
  const auto a = make_view(input, fixture.input_shape, fixture.input_strides);
  const auto b = make_view(other, fixture.other_shape, fixture.other_strides);
  const auto y = make_view(output, fixture.output_shape, fixture.output_strides);
  const auto z = make_view(rebound, fixture.output_shape, fixture.output_strides);
  const auto run_legacy = [&](const Tensor &first, const Tensor &second) {
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto config = Add::DefaultConfig(context.device.type());
    require(config.implementation_index() == 0 && Add::CanMake(config, a, b, alpha, first),
            "legacy Add default or support query changed");
    Handle handle;
    handle.set_stream(context.stream);
    auto instance = Add::Make(config, a, b, alpha, first);
    require(!instance->capture_safe() && !instance->workspace_size_in_bytes(),
            "legacy Add resource protocol changed");
    (*instance)(handle, a, b, alpha, first);
    check(rt::StreamSynchronize(context.stream), "first legacy call");
    (*instance)(handle, a, b, alpha, second);
    if (alpha == 1.0) {
      require(Add::CanMake(config, a, b, first), "legacy short overload support changed");
      Buffer<float> short_result(context.stream, fixture.initial);
      const auto result = make_view(short_result, fixture.output_shape, fixture.output_strides);
      Add::Call(handle, config, a, b, result);
      short_result.compare(fixture.expected);
    }
#else
    (void)first;
    (void)second;
    throw std::invalid_argument("legacy mode requires a dual-interface SDK");
#endif
  };
  if (test.legacy) {
    run_legacy(y, z);
  } else {
    auto plan = functional::prepare_add_v2(context, a, b, y, {alpha});
    require(!plan.capture_safe(), "unexpected graph capture capability");
    plan.run(context, {a, b, y});
    plan.run(context, {a, b, z});
    if (test.mixed) {
      output.compare(fixture.expected);
      rebound.compare(fixture.expected);
      Buffer<float> first(context.stream, fixture.initial), second(context.stream, fixture.initial);
      run_legacy(make_view(first, fixture.output_shape, fixture.output_strides),
                 make_view(second, fixture.output_shape, fixture.output_strides));
      first.compare(fixture.expected);
      second.compare(fixture.expected);
      plan.run(context, {a, b, y});
    }
  }
  output.compare(fixture.expected);
  rebound.compare(fixture.expected);
  input.compare(fixture.input);
  other.compare(fixture.other);
  std::cout << "PASS shared AddV2 alpha=" << alpha << '\n';
}

void check_reduced(const TestContext &test, DataType dtype,
                   std::uint16_t one, std::uint16_t two, std::uint16_t three) {
  const auto &context = test.execution;
  Buffer<std::uint16_t> input(context.stream, {one, two}), other(context.stream, {one});
  Buffer<std::uint16_t> output(context.stream, {0, 0});
  const auto a = input.view(context.device, {2}, dtype);
  const auto b = other.view(context.device, {1}, dtype);
  const auto y = output.view(context.device, {2}, dtype);
  if (!test.legacy) {
    functional::add_v2(context, a, b, y);
    const auto &registry = sdk::global_registry();
    require(!registry.can_prepare<Contract>(context, {a, b, a}, {}) &&
                !registry.can_prepare<Contract>(Context(context.device), {a, b, y}, {}),
            "AddV2 accepted aliasing output or an implicit stream");
  } else {
#if INFINIOPS_ENABLE_LM_COMPAT
    Handle handle;
    handle.set_stream(context.stream);
    Add::Call(handle, Add::DefaultConfig(context.device.type()), a, b, y);
#else
    throw std::invalid_argument("legacy mode requires a dual-interface SDK");
#endif
  }
  output.compare({two, three});
  std::cout << "PASS AddV2 reduced dtype " << int(dtype) << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2 || argc == 3, "pass the physical Ascend device index and optional mode");
    const auto legacy = argc == 3 && std::string_view(argv[2]) == "legacy";
    const auto mixed = argc == 3 && std::string_view(argv[2]) == "mixed";
    require(argc == 2 || legacy || mixed, "unknown AddV2 test mode");
    const auto device = select_device(std::stoi(argv[1]));
    if (!legacy) {
      const auto ids = sdk::global_registry().provider_ids<Contract>(device.type());
      require(ids == std::vector<std::string>{std::string("pilot.ascend.add.0:") + Contract::hash},
              "expected one modern Ascend AddV2 provider");
    }
    Stream stream;
    TestContext context{Context(device), legacy, mixed};
    context.execution.stream = stream.value;
#include "cases.inc"
    check_reduced(context, DataType::kFloat16, 0x3c00, 0x4000, 0x4200);
    check_reduced(context, DataType::kBFloat16, 0x3f80, 0x4000, 0x4040);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
