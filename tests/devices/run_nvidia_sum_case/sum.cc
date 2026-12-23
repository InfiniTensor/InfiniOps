#include <infini/ops/build_config.h>
#include <infini/ops/contracts/sum.h>
#include <infini/ops/testing/nvidia_unary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Sum;

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> data{1, 2, 3, 99, 4, 5, 6};
  const std::vector<float> initial(4, -37.F), expected{5, 7, 9, -37.F};
  Buffer input(data), moved_input(data), output(initial), moved_output(initial);
  const auto make_input = [&](const Buffer &buffer) {
    return Tensor(buffer.data.get(), {2, 3}, DataType::kFloat32, original.device, {4, 1});
  };
  const auto make_output = [&](const Buffer &buffer) {
    return Tensor(buffer.data.get(), {3}, DataType::kFloat32, original.device);
  };
  const auto x = make_input(input), u = make_input(moved_input);
  const auto y = make_output(output), v = make_output(moved_output);
  const std::optional<std::vector<std::int64_t>> dim{std::vector<std::int64_t>{0}};
  auto plan = functional::prepare_sum(original, x, y, {dim, false});
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "Sum changed capture or workspace eligibility");
  const auto &registry = sdk::global_registry();
  const Contract::Attrs negative_axis{std::vector<std::int64_t>{-2}, false};
  require(!registry.can_prepare<Contract>(original, {x, y}, negative_axis),
          "pinned Sum unexpectedly admitted an implicit negative axis");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_single_kernel_graph(stream, moved_output, initial, expected, [&] { plan.run(rebound, {u, v}); });
  require(input.read() == data && moved_input.read() == data, "Sum modified a read-only input");
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Sum::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  const std::optional<DataType> dtype{DataType::kFloat32};
  require(config.implementation_index() == Config::kAutomaticImplementation &&
              Sum::CanMake(config, x, dim, false, std::nullopt, y) &&
              Sum::CanMake(slot, x, dim, false, dtype, y) &&
              !Sum::CanMake(slot, x, dim, false, DataType::kFloat16, y),
          "legacy Sum changed dtype or default/slot selection");
  auto legacy = Sum::Make(slot, x, dim, false, dtype, y);
  require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy Sum changed capture or workspace eligibility");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_single_kernel_graph(stream, moved_output, initial, expected,
                             [&] { (*legacy)(handle, u, dim, false, dtype, v); });
  moved_output.reset(initial);
  bool rejected = false;
  try {
    (*legacy)(handle, u, dim, false, std::nullopt, v);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected && moved_output.read() == initial, "changed legacy dtype binding wrote output");
  Sum::Call(handle, config, u, dim, false, std::nullopt, v);
  checked(cudaStreamSynchronize(stream));
  require(moved_output.read() == expected, "legacy Sum Call changed output");
#endif
  std::cout << "BITS";
  for (float value : moved_output.read()) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}

void verify_reduced(const Context &context, DataType dtype, const char *label,
                    const std::vector<std::uint16_t> &values, std::uint16_t one) {
  using namespace testing::nvidia_suite;
  auto input = buffer(values);
  auto output = buffer(std::vector<std::uint16_t>{0xffff, 0x5555});
  const Tensor x(input.get(), {3}, dtype, context.device);
  const Tensor y(output.get(), {}, dtype, context.device);
  functional::sum(context, x, y, {std::vector<std::int64_t>{0}, false});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream)));
  std::vector<std::uint16_t> result(2);
  download(output.get(), result);
  require(result == std::vector<std::uint16_t>{one, 0x5555},
          "Sum lost FP32 accumulation or modified the scalar guard");
  std::cout << "BITS " << label << ' ' << std::hex << result.front() << std::dec << '\n';
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.sum.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.sum";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA Sum provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_graph(original, rebound);
    verify_reduced(original, DataType::kFloat16, "fp16", {0x6800, 0x3c00, 0xe800}, 0x3c00);
    verify_reduced(original, DataType::kBFloat16, "bf16", {0x4380, 0x3f80, 0xc380}, 0x3f80);
    std::cout << "NVIDIA_SUM_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
