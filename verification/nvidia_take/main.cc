#include <infini/ops/build_config.h>
#include <infini/ops/contracts/take.h>
#include <infini/ops/testing/nvidia_binary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Take;

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> values{1, 2, 3, 4, 99};
  const std::vector<float> initial(5, -37.F), expected{4, 2, 2, 1, -37.F};
  const std::vector<std::int64_t> indices{-1, 1, 1, 0};
  Buffer input(values), moved_input(values), output(initial), moved_output(initial);
  auto index = testing::nvidia_suite::buffer(indices);
  auto moved_index = testing::nvidia_suite::buffer(indices);
  const auto view = [&](const Buffer &buffer) {
    return Tensor(buffer.data.get(), {2, 2}, DataType::kFloat32, original.device);
  };
  const Tensor p(index.get(), {2, 2}, DataType::kInt64, original.device);
  const Tensor p2(moved_index.get(), {2, 2}, DataType::kInt64, original.device);
  const auto x = view(input), u = view(moved_input), y = view(output), v = view(moved_output);
  auto plan = functional::prepare_take(original, x, p, y);
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "Take changed capture or workspace eligibility");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  bool rejected = false;
  try {
    plan.run(rebound, {u, p2, u});
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected && moved_input.read() == values, "Take alias rejection wrote input");
  verify_single_kernel_graph(stream, moved_output, initial, expected,
                             [&] { plan.run(rebound, {u, p2, v}); });
  auto observed_indices = indices;
  testing::nvidia_suite::download(moved_index.get(), observed_indices);
  require(observed_indices == indices && moved_input.read() == values,
          "Take mutated a read-only input");
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Take::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  require(config.implementation_index() == Config::kAutomaticImplementation &&
              Take::CanMake(config, x, p, y) && Take::CanMake(slot, x, p, y),
          "legacy Take changed automatic/slot support");
  auto legacy = Take::Make(slot, x, p, y);
  require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy Take changed capture or workspace eligibility");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_single_kernel_graph(stream, moved_output, initial, expected,
                             [&] { (*legacy)(handle, u, p2, v); });
  moved_output.reset(initial);
  Take::Call(handle, config, u, p2, v);
  checked(cudaStreamSynchronize(stream));
  require(moved_output.read() == expected, "legacy Take Call changed the output");
#endif
  std::cout << "BITS";
  for (float element : moved_output.read()) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &element, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}

void verify_wide_storage(const Context &context) {
  using namespace testing::nvidia_suite;
  constexpr std::uint64_t first = 0xfedcba9876543210ULL, second = 0x0123456789abcdefULL;
  constexpr std::uint64_t guard = 0xff00ff00ff00ff00ULL;
  auto x = buffer(std::vector<std::uint64_t>{first, second});
  auto p = buffer(std::vector<std::int64_t>{-1, -2, 0});
  auto y = buffer(std::vector<std::uint64_t>(4, guard));
  functional::take(context, Tensor(x.get(), {2}, DataType::kUInt64, context.device),
                   Tensor(p.get(), {3}, DataType::kInt64, context.device),
                   Tensor(y.get(), {3}, DataType::kUInt64, context.device));
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream)));
  std::vector<std::uint64_t> actual(4);
  download(y.get(), actual);
  require(actual == std::vector<std::uint64_t>{second, first, first, guard},
          "Take changed the 64-bit payload or its guard");
  std::cout << "BITS uint64";
  for (const auto value : actual)
    std::cout << ' ' << std::hex << value;
  std::cout << std::dec << '\n';
}

void verify_invalid_index(const Context &context) {
  using namespace testing::nvidia_suite;
  auto x = buffer(std::vector<float>{1, 2, 3, 4});
  auto p = buffer(std::vector<std::int64_t>{-5});
  auto y = buffer(std::vector<float>{-37});
  const Tensor input(x.get(), {4}, DataType::kFloat32, context.device);
  const Tensor indices(p.get(), {1}, DataType::kInt64, context.device);
  const Tensor output(y.get(), {1}, DataType::kFloat32, context.device);
  auto plan = functional::prepare_take(context, input, indices, output);
  try {
    plan.run(context, {input, indices, output});
  } catch (const std::runtime_error &) {
    // The launch check may already observe the asynchronous device error.
  }
  const auto status = cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream));
  require(status == cudaErrorIllegalInstruction || status == cudaErrorLaunchFailure,
          "out-of-range Take index did not produce a CUDA device failure");
  std::cout << "NVIDIA_TAKE_INVALID_INDEX_DEVICE_ERROR " << static_cast<int>(status) << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.take.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.take";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA Take provider");
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    if (argc == 2 && std::string_view(argv[1]) == "--invalid-index") {
      verify_invalid_index(original);
      return 0;
    }
#include "cases.inc"
    verify_graph(original, rebound);
    verify_wide_storage(original);
    std::cout << "NVIDIA_TAKE_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
