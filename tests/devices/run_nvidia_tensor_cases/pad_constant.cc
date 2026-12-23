#include <infini/ops/build_config.h>
#include <infini/ops/contracts/pad_constant.h>
#include <infini/ops/testing/tensor_cases.h>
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
using Contract = contracts::PadConstant;

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> values{1, 2, 93, 3, 4, 94};
  const std::vector<float> initial(10, -37.F);
  const std::vector<float> expected{-3, 1, 2, -3, -37, -3, 3, 4, -3, -37};
  Buffer input(values), moved_input(values), output(initial), moved_output(initial);
  const auto input_view = [&](const Buffer &buffer) {
    return Tensor(buffer.data.get(), {2, 2}, DataType::kFloat32, original.device, {3, 1});
  };
  const auto output_view = [&](const Buffer &buffer) {
    return Tensor(buffer.data.get(), {2, 4}, DataType::kFloat32, original.device, {5, 1});
  };
  const auto x = input_view(input), u = input_view(moved_input);
  const auto y = output_view(output), v = output_view(moved_output);
  const std::vector<std::int64_t> padding{1, 1};
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  auto plan = functional::prepare_pad_constant(original, x, y, {padding, -3.0});
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "typed Pad changed capture or workspace eligibility");
  verify_single_kernel_graph(stream, moved_output, initial, expected, [&] { plan.run(rebound, {u, v}); });
  const auto &registry = sdk::global_registry();
  require(!registry.can_prepare<Contract>(rebound, {u, u}, {}) &&
              registry.can_prepare<Contract>(rebound, {u, u}, {{0, 0}, 0.0}),
          "typed Pad changed the pinned empty list or exact identity alias domain");
  functional::pad_constant(rebound, u, u, {{0, 0}, 0.0});
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Pad::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  require(config.implementation_index() == Config::kAutomaticImplementation &&
              Pad::CanMake(config, x, padding, "constant", -3.0, y) &&
              Pad::CanMake(slot, x, padding, "constant", -3.0, y) &&
              !Pad::CanMake(slot, x, padding, "reflect", -3.0, y),
          "legacy Pad changed default, slot or mode support");
  auto legacy = Pad::Make(slot, x, padding, "constant", -3.0, y);
  require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy Pad changed capture or workspace eligibility");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_single_kernel_graph(stream, moved_output, initial, expected,
                             [&] { (*legacy)(handle, u, padding, "constant", -3.0, v); });
  moved_output.reset(initial);
  Pad::Call(handle, config, u, padding, "constant", -3.0, v);
  checked(cudaStreamSynchronize(stream));
  require(moved_output.read() == expected, "legacy Pad Call changed the output");
#endif
  checked(cudaStreamSynchronize(stream));
  require(input.read() == values && moved_input.read() == values && output.read() == initial,
          "Pad Graph modified read-only or obsolete bindings");
  std::cout << "BITS replay";
  for (const auto element : moved_output.read()) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &element, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}

void verify_signed_zero(const Context &context) {
  using namespace testing::nvidia_suite;
  const std::vector<double> values{42.0}, initial{11.0, 11.0, 11.0, 99.0};
  auto input = buffer(values), output = buffer(initial);
  const Tensor x(input.get(), {1}, DataType::kFloat64, context.device);
  const Tensor y(output.get(), {3}, DataType::kFloat64, context.device);
  const std::vector<std::int64_t> padding{1, 1};
  const std::vector<std::uint64_t> expected{0x8000000000000000ULL, 0x4045000000000000ULL,
                                            0x8000000000000000ULL, 0x4058c00000000000ULL};
  const auto verify = [&] {
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream)));
    std::vector<std::uint64_t> result(initial.size());
    download(output.get(), result);
    require(result == expected, "FP64 Pad lost the sign bit or wrote a guard");
    return result;
  };
  functional::pad_constant(context, x, y, {padding, -0.0});
  const auto result = verify();
#if INFINIOPS_ENABLE_LM_COMPAT
  auto config = Pad::DefaultConfig(context.device.type());
  auto legacy = Pad::Make(config, x, padding, "constant", -0.0, y);
  Handle handle;
  handle.set_stream(context.stream);
  bool rejected = false;
  try {
    (*legacy)(handle, x, padding, "constant", std::nullopt, y);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "legacy Pad silently changed a prepared signed zero fill");
  verify();
  auto legacy_out = buffer(initial);
  const Tensor separate(legacy_out.get(), {3}, DataType::kFloat64, context.device);
  (*legacy)(handle, x, padding, "constant", -0.0, separate);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream)));
  std::vector<std::uint64_t> legacy_result(initial.size());
  download(legacy_out.get(), legacy_result);
  require(legacy_result == expected, "legacy Pad failed with prepared signed zero and rebound output");
#endif
  std::cout << "BITS fp64";
  for (auto bits : result)
    std::cout << ' ' << std::hex << bits;
  std::cout << std::dec << '\n';
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.pad.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.pad";
#endif
    const auto &registry = sdk::global_registry();
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA Pad provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_graph(original, rebound);
    verify_signed_zero(original);
    std::cout << "NVIDIA_PAD_CONSTANT_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
