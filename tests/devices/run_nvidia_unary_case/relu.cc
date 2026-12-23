#include <infini/ops/build_config.h>
#include <infini/ops/contracts/relu.h>
#include <infini/ops/testing/nvidia_unary_suite.h>
#include "../nvidia_component.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Relu;

void verify_overlap(const Context &original, const Context &rebound) {
  using namespace testing::nvidia_suite;
  constexpr std::int64_t large = 9007199254740993;
  const std::vector<std::int64_t> initial{std::numeric_limits<std::int64_t>::min(),
                                          large, -2, 5, 99};
  auto input = buffer(initial);
  auto out = buffer(std::vector<std::int64_t>(initial.size(), -37));
  auto aliased = buffer(initial);
  const auto view = [&](void *data) {
    return Tensor(data, {4}, DataType::kInt64, original.device);
  };
  auto *shared = static_cast<std::int64_t *>(aliased.get());
  const auto x = view(input.get()), y = view(out.get());
  const auto a = view(shared), b = view(shared + 1);
  auto plan = functional::prepare_relu(original, x, y);
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "ReLU changed capture or workspace policy");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  std::vector<std::int64_t> result(initial.size());
  const auto reset = [&] {
    checked(cudaMemcpy(aliased.get(), initial.data(), initial.size() * sizeof(std::int64_t),
                       cudaMemcpyHostToDevice));
  };
  const auto verify = [&](const std::vector<std::int64_t> &expected, bool record) {
    checked(cudaStreamSynchronize(stream));
    download(aliased.get(), result);
    require(result == expected, "ReLU changed signed integer values or overlap semantics");
    if (record) {
      std::cout << "BITS";
      for (const auto value : result)
        std::cout << ' ' << std::hex << static_cast<std::uint64_t>(value);
      std::cout << std::dec << '\n';
    }
  };
  const std::vector<std::int64_t> forward{initial[0], 0, large, 0, 5};
  const std::vector<std::int64_t> reverse{large, 0, 5, 99, 99};
  const std::vector<std::int64_t> inplace{0, large, 0, 5, 99};
  plan.run(rebound, {a, b});
  verify(forward, true);
  reset();
  plan.run(rebound, {b, a});
  verify(reverse, true);
  reset();
  plan.run(rebound, {a, a});
  verify(inplace, true);
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Relu::DefaultConfig(original.device.type());
  require(config.implementation_index() == 0 && Relu::CanMake(config, x, y),
          "legacy ReLU changed slot or support");
  auto legacy = Relu::Make(config, x, y);
  require(!legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
          "legacy ReLU changed capture or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  reset();
  (*legacy)(handle, a, b);
  verify(forward, false);
  reset();
  Relu::Call(handle, config, b, a);
  verify(reverse, false);
#endif
}
} // namespace

int main() {
  return run_rebind_component<Contract>(
      "nvidia.cuda.relu", "lm.native.nvidia.relu.0:",
      "unexpected NVIDIA ReLU provider",
      "NVIDIA_RELU_SHARED_AND_OVERLAP_PASS", verify_overlap);
}
