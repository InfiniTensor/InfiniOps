#include <infini/ops/build_config.h>
#include <infini/ops/contracts/copy.h>
#include <infini/ops/testing/unary_suite.h>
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
using Contract = contracts::Copy;

void run_case(const Context &context, const Context &rebound,
              const testing::UnaryCase &fixture, bool non_blocking) {
  const auto initial = fixture.initial.empty() ? std::vector<float>{-37} : fixture.initial;
  const auto expected = fixture.expected.empty() ? initial : fixture.expected;
  Buffer<float> input(context.stream, fixture.input), output(context.stream, initial);
  Buffer<float> input_new(rebound.stream, fixture.input), output_new(rebound.stream, initial);
  const auto make_view = [&](const Buffer<float> &buffer, const Tensor::Shape &shape,
                             const Tensor::Strides &strides) {
    auto view = buffer.view(context.device, shape, DataType::kFloat32);
    return Tensor(view.data(), shape, view.dtype(), view.device(), testing::suite_strides(shape, strides));
  };
  const auto x = make_view(input, fixture.input_shape, fixture.input_strides);
  const auto y = make_view(output, fixture.output_shape, fixture.output_strides);
  const auto x_new = make_view(input_new, fixture.input_shape, fixture.input_strides);
  const auto y_new = make_view(output_new, fixture.output_shape, fixture.output_strides);
  auto plan = functional::prepare_copy(context, x, y, {non_blocking});
  require(!plan.capture_safe(), "unexpected Ascend Copy graph capability");
  plan.run(context, {x, y});
  output.compare(expected);
  plan.run(rebound, {x_new, y_new});
  output_new.compare(expected);

#if INFINIOPS_ENABLE_LM_COMPAT
  Buffer<float> legacy_out(context.stream, initial), legacy_new(rebound.stream, initial);
  const auto old_y = make_view(legacy_out, fixture.output_shape, fixture.output_strides);
  const auto old_y_new = make_view(legacy_new, fixture.output_shape, fixture.output_strides);
  const auto config = Copy::DefaultConfig(context.device.type());
  require(config.implementation_index() == 0 && Copy::CanMake(config, x, non_blocking, old_y),
          "legacy Copy default or support query changed");
  Handle handle;
  handle.set_stream(context.stream);
  Copy::Call(handle, config, x, non_blocking, old_y);
  legacy_out.compare(expected);
  auto instance = Copy::Make(config, x, non_blocking, old_y);
  require(!instance->capture_safe() && instance->workspace_size_in_bytes() == 0,
          "legacy Copy resource protocol changed");
  handle.set_stream(rebound.stream);
  (*instance)(handle, x_new, non_blocking, old_y_new);
  legacy_new.compare(expected);
#endif
  input.compare(fixture.input);
  input_new.compare(fixture.input);
  std::cout << "PASS shared Copy rank=" << y.ndim() << " count=" << y.numel() << '\n';
}

void check_alias(const Context &context) {
  Buffer<float> data(context.stream, {1, 2, 3});
  auto view = data.view(context.device, {2}, DataType::kFloat32);
  functional::copy(context, view, view);
  data.compare({1, 2, 3});
  auto *offset = static_cast<float *>(view.data()) + 1;
  const Tensor overlapping(offset, {2}, view.dtype(), view.device());
  const auto &registry = sdk::global_registry();
  require(!registry.can_prepare<Contract>(context, {view, overlapping}, {}) &&
              !registry.can_prepare<Contract>(Context(context.device), {view, view}, {}),
          "Copy accepted overlapping distinct views or no stream");
  std::cout << "PASS Copy alias and support checks\n";
}

void check_reduced_dtype(const Context &context, DataType dtype,
                         std::uint16_t one, std::uint16_t minus_two) {
  const std::vector<std::uint16_t> values{one, minus_two};
  Buffer<std::uint16_t> input(context.stream, values), output(context.stream, {0, 0, 0, 0});
  const auto x = input.view(context.device, {1, 2}, dtype);
  const auto y = output.view(context.device, {2, 2}, dtype);
  functional::copy(context, x, y);
  input.compare(values);
  output.compare({one, minus_two, one, minus_two});
#if INFINIOPS_ENABLE_LM_COMPAT
  Buffer<std::uint16_t> legacy(context.stream, {0, 0, 0, 0});
  const auto z = legacy.view(context.device, {2, 2}, dtype);
  Handle handle;
  handle.set_stream(context.stream);
  const auto config = Copy::DefaultConfig(context.device.type());
  require(Copy::CanMake(config, x, false, z), "legacy reduced dtype support changed");
  Copy::Call(handle, config, x, false, z);
  legacy.compare({one, minus_two, one, minus_two});
#endif
  std::cout << "PASS Copy reduced dtype " << int(dtype) << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "pass the physical Ascend device index");
    const auto device = select_device(std::stoi(argv[1]));
    const auto ids = sdk::global_registry().provider_ids<Contract>(device.type());
    require(ids == std::vector<std::string>{std::string("pilot.ascend.copy.0:") + Contract::hash},
            "expected one modern Ascend Copy provider");
    Context context(device), rebound(device);
    Stream first, second;
    context.stream = first.value;
    rebound.stream = second.value;
#include "cases.inc"
    check_alias(context);
    check_reduced_dtype(context, DataType::kFloat16, 0x3c00, 0xc000);
    check_reduced_dtype(context, DataType::kBFloat16, 0x3f80, 0xc000);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
