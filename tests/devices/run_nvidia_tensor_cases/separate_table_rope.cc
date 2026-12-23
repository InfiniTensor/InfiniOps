#include <infini/ops/build_config.h>
#include <infini/ops/contracts/separate_table_rope.h>
#include <infini/ops/testing/tensor_cases.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::SeparateTableRope;

void verify_mixed_tables(const Context &original, const Context &rebound) {
  using namespace testing::nvidia_suite;
  constexpr std::uint16_t one = 0x3f80, two = 0x4000, three = 0x4040, four = 0x4080;
  constexpr std::uint16_t negative_three = 0xc040, negative_four = 0xc080, guard = 0x5555;
  std::vector<std::uint16_t> input, expected;
  for (bool rotated : {false, true, true, false}) {
    input.insert(input.end(), {one, two, three, four, guard});
    if (rotated)
      expected.insert(expected.end(), {negative_three, negative_four, one, two, guard});
    else
      expected.insert(expected.end(), {one, two, three, four, guard});
  }
  const std::vector<std::uint16_t> initial(input.size(), guard);
  auto source = buffer(input), moved_source = buffer(input);
  auto output = buffer(initial), moved_output = buffer(initial);
  auto p_buffer = buffer(std::vector<std::int32_t>{0, 1, 77, 1, 0});
  Buffer sine({0, 0, 1, 1}), cosine({1, 1, 0, 0});
  const auto view = [&](void *storage) {
    return Tensor(storage, {2, 2, 1, 4}, DataType::kBFloat16, original.device, {10, 5, 4, 1});
  };
  const Tensor p(p_buffer.get(), {2, 2}, DataType::kInt32, original.device, {3, 1});
  const Tensor s(sine.data.get(), {2, 2}, DataType::kFloat32, original.device);
  const Tensor c(cosine.data.get(), {2, 2}, DataType::kFloat32, original.device);
  const auto x = view(source.get()), y = view(output.get());
  const auto u = view(moved_source.get()), v = view(moved_output.get());
  const auto &registry = sdk::global_registry();
  require(!registry.can_prepare<Contract>(original, {x, p, s, c, y}, {false}),
          "packed BF16 adjacent pairs accepted misaligned row starts");
  require(!registry.can_prepare<Contract>(original, {x, p, s, c, x}, {true}),
          "separate-table RoPE admitted input/output aliasing");
  auto plan = functional::prepare_separate_table_rope(original, x, p, s, c, y, {true});
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "separate-table RoPE changed host replay or workspace eligibility");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  plan.run(rebound, {u, p, s, c, v});
  checked(cudaStreamSynchronize(stream));
  auto actual = initial, preserved_input = initial;
  download(moved_output.get(), actual);
  download(moved_source.get(), preserved_input);
  require(actual == expected && preserved_input == input,
          "mixed-dtype split halves changed values or row padding");
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = SeparateTableRope::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  require(config.implementation_index() == Config::kAutomaticImplementation &&
              SeparateTableRope::CanMake(config, x, p, s, c, true, y) &&
              !SeparateTableRope::CanMake(slot, x, p, s, c, false, y),
          "legacy separate-table RoPE changed layout or automatic selection");
  auto legacy = SeparateTableRope::Make(slot, x, p, s, c, true, y);
  require(!legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy separate-table RoPE changed host replay or workspace eligibility");
  Handle handle;
  handle.set_stream(rebound.stream);
  checked(cudaMemcpy(moved_output.get(), initial.data(), initial.size() * sizeof(std::uint16_t),
                     cudaMemcpyHostToDevice));
  (*legacy)(handle, u, p, s, c, true, v);
  checked(cudaStreamSynchronize(stream));
  download(moved_output.get(), actual);
  require(actual == expected, "legacy mixed-dtype RoPE changed results after stream rebinding");
#endif
  std::cout << "BITS";
  for (auto element : actual)
    std::cout << ' ' << std::hex << element;
  std::cout << std::dec << '\n';
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.separate_table_rope.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.separate_table_rope";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA separate-table RoPE provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_mixed_tables(original, rebound);
    std::cout << "NVIDIA_SEPARATE_TABLE_ROPE_SHARED_AND_REBIND_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
