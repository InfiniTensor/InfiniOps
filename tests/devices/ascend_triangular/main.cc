#include <infini/ops/build_config.h>
#include <infini/ops/contracts/tril.h>
#include <infini/ops/contracts/triu.h>
#include <infini/ops/testing/unary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../ascend_common/device_fixture.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
#if !INFINIOPS_ENABLE_LM_COMPAT
using Tril = void;
using Triu = void;
#endif

struct CaseContext {
  Context execution;
  std::string mode;
};

template <class LegacyKey, class Contract>
void run_case(const CaseContext &test, const testing::UnaryCase &fixture, std::int64_t diagonal) {
  const auto &context = test.execution;
  require(fixture.output_shape.size() == 2, "expected a rank-two triangular fixture");
  const auto rows = fixture.output_shape[0];
  const auto columns = fixture.output_shape[1];
  const auto strides = testing::suite_strides(fixture.output_shape, fixture.output_strides);
  std::vector<float> expected;
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t column = 0; column < columns; ++column)
      expected.push_back(fixture.expected.at(row * strides[0] + column * strides[1]));

  Buffer<float> src(context.stream, fixture.input), original(context.stream, fixture.input);
  Buffer<float> rebound(context.stream, fixture.input), aliased(context.stream, fixture.input);
  const auto x = src.view(context.device, fixture.input_shape, DataType::kFloat32);
  const auto y = original.view(context.device, fixture.output_shape, DataType::kFloat32);
  const auto z = rebound.view(context.device, fixture.output_shape, DataType::kFloat32);
  const auto alias = aliased.view(context.device, fixture.input_shape, DataType::kFloat32);

  if (test.mode == "modern") {
    const auto &registry = sdk::global_registry();
    const char *physical_id = std::is_same_v<Contract, contracts::Triu>
                                  ? "pilot.ascend.triu.0:" : "pilot.ascend.tril.0:";
    require(registry.provider_ids<Contract>(context.device.type()) ==
                std::vector<std::string>{std::string(physical_id) + Contract::hash},
            "typed triangular provider ID changed");
    Buffer<float> padded(context.stream, fixture.initial);
    const Tensor strided(padded.view(context.device, fixture.output_shape, DataType::kFloat32).data(),
                         fixture.output_shape, DataType::kFloat32, context.device, strides);
    require(!registry.can_prepare<Contract>(context, {x, strided}, {diagonal}) &&
                !registry.can_prepare<Contract>(Context(context.device), {x, y}, {diagonal}),
            "typed provider accepted padded output or default stream");
    auto plan = registry.prepare<Contract>(context, {x, y}, {diagonal});
    require(!plan.capture_safe() && !plan.workspace_size_in_bytes(),
            "unexpected typed triangular resource protocol");
    plan.run(context, {x, z});
    registry.prepare<Contract>(context, {alias, alias}, {diagonal}).run(context, {alias, alias});
  } else {
#if INFINIOPS_ENABLE_LM_COMPAT
    auto config = LegacyKey::DefaultConfig(context.device.type());
    require(config.implementation_index() == 0 && LegacyKey::CanMake(config, x, diagonal, y),
            "old triangular default or support query changed");
    Handle handle;
    handle.set_stream(context.stream);
    auto plan = LegacyKey::Make(config, x, diagonal + 1, y);
    require(!plan->capture_safe() && !plan->workspace_size_in_bytes(),
            "old triangular resource protocol changed");
    (*plan)(handle, x, diagonal, z);
    LegacyKey::Call(handle, config, alias, diagonal, alias);
#else
    throw std::invalid_argument("legacy mode requires a dual-interface SDK");
#endif
  }
  src.compare(fixture.input);
  original.compare(fixture.input);
  rebound.compare(expected);
  aliased.compare(expected);
  std::cout << "PASS " << (std::is_same_v<Contract, contracts::Triu> ? "TRIU" : "TRIL")
            << " diagonal=" << diagonal << ' ' << test.mode << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "pass device and mode");
    CaseContext context{Context(select_device(std::stoi(argv[1]))), argv[2]};
    require(context.mode == "legacy" || context.mode == "modern", "unknown verification mode");
    Stream stream;
    context.execution.stream = stream.value;
#include "triu_cases.inc"
#include "tril_cases.inc"
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
