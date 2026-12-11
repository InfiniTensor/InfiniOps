#include <infini/ops/build_config.h>
#include <infini/ops/contracts/quick_gelu.h>
#include <infini/ops/testing/nvidia_unary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::QuickGelu;

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> values{-2, 0, 99, 1, 2, 99};
  const std::vector<float> initial(values.size(), -37.F);
  Buffer input(values), moved_input(values), out(initial), moved_out(initial);
  const auto view = [&](const Buffer &storage) {
    return Tensor(storage.data.get(), {2, 2}, DataType::kFloat32, original.device, {3, 1});
  };
  const auto x = view(input), y = view(out), u = view(moved_input), v = view(moved_out);
  auto plan = functional::prepare_quick_gelu(original, x, y);
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "QuickGelu changed capture or workspace policy");
  const Tensor partial(static_cast<float *>(input.data.get()) + 1, {2, 2},
                       DataType::kFloat32, original.device, {3, 1});
  require(!sdk::global_registry().can_prepare<Contract>(original, {x, partial}, {}),
          "QuickGelu admitted partially aliased storage");
  plan.run(original, {x, y});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(original.stream)));
  const auto expected = out.read();
  require(expected[2] == -37.F && expected[5] == -37.F, "QuickGelu wrote row padding");
  for (const auto element : {0, 1, 3, 4})
    require(std::abs(expected[element] - values[element] / (1.0 + std::exp(-1.702 * values[element]))) < 1e-6,
            "QuickGelu disagrees with the independent sigmoid reference");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_single_kernel_graph(stream, moved_out, initial, expected, [&] { plan.run(rebound, {u, v}); });
  auto alias_expected = expected;
  alias_expected[2] = alias_expected[5] = 99;
  auto alias = functional::prepare_quick_gelu(original, x, x);
  verify_single_kernel_graph(stream, moved_input, values, alias_expected,
                             [&] { alias.run(rebound, {u, u}); });
  require(input.read() == values, "QuickGelu mutated the disjoint input");
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = QuickGelu::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  require(config.implementation_index() == Config::kAutomaticImplementation &&
              QuickGelu::CanMake(config, x, y) && QuickGelu::CanMake(slot, x, x),
          "legacy QuickGelu lost the automatic or slot zero route");
  auto legacy = QuickGelu::Make(slot, x, x);
  require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy QuickGelu changed capture or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_single_kernel_graph(stream, moved_input, values, alias_expected,
                             [&] { (*legacy)(handle, u, u); });
  moved_out.reset(initial);
  QuickGelu::Call(handle, config, x, v);
  checked(cudaStreamSynchronize(stream));
  require(moved_out.read() == expected, "legacy QuickGelu Call changed the result");
#endif
  std::cout << "BITS fp32";
  for (float value : expected) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}

void verify_reduced(const Context &context, DataType dtype, const char *label,
                    const std::vector<std::uint16_t> &values) {
  using namespace testing::nvidia_suite;
  auto input = buffer(values), output = buffer(std::vector<std::uint16_t>(values.size(), 0xffff));
  const Tensor x(input.get(), {values.size()}, dtype, context.device);
  const Tensor y(output.get(), {values.size()}, dtype, context.device);
  const auto stream = static_cast<cudaStream_t>(context.stream);
  functional::quick_gelu(context, x, y);
  checked(cudaStreamSynchronize(stream));
  std::vector<std::uint16_t> expected(values.size()), observed_input(values.size());
  download(output.get(), expected);
  download(input.get(), observed_input);
  require(observed_input == values && expected[2] == 0, "QuickGelu reduced precision storage changed");
  functional::quick_gelu(context, x, x);
  checked(cudaStreamSynchronize(stream));
  download(input.get(), observed_input);
  require(observed_input == expected, "reduced precision alias result differs from disjoint execution");
  std::cout << "BITS " << label;
  for (auto bits : expected)
    std::cout << ' ' << std::hex << bits;
  std::cout << std::dec << '\n';
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.quick_gelu.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.quick_gelu";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA QuickGelu provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_graph(original, rebound);
    verify_reduced(original, DataType::kFloat16, "fp16", {0xc200, 0xbd00, 0, 0x3000, 0x3c00, 0x4200});
    verify_reduced(original, DataType::kBFloat16, "bf16", {0xc040, 0xbfa0, 0, 0x3e00, 0x3f80, 0x4040});
    std::cout << "NVIDIA_QUICK_GELU_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
