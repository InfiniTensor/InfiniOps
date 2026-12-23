#include <infini/ops/build_config.h>
#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/mul_scalar.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"
#include "../nvidia_binary_suite.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using TensorContract = contracts::Mul;
using ScalarContract = contracts::MulScalar;

void report_bits(const std::vector<float> &values) {
  std::cout << "BITS";
  for (float value : values) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> values{1, -2, 99, 3, 4, 99};
  const std::vector<float> initial(values.size(), -37.F);
  const std::vector<float> tensor_expected{3, 8, -37, 9, -16, -37};
  const std::vector<float> scalar_expected{-0.5F, 1, 99, -1.5F, -2, 99};
  Buffer input(values), moved_input(values), other({3, -4});
  Buffer out(initial), moved_out(initial);
  const auto view = [&](const Buffer &storage) {
    return Tensor(storage.data.get(), {2, 2}, DataType::kFloat32, original.device, {3, 1});
  };
  const auto x = view(input), u = view(moved_input), y = view(out), v = view(moved_out);
  const Tensor b(other.data.get(), {2}, DataType::kFloat32, original.device);
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  auto tensor_plan = functional::prepare_mul(original, x, b, y);
  auto scalar_plan = functional::prepare_mul_scalar(original, x, x, {-0.5});
  require(tensor_plan.capture_safe() && !tensor_plan.workspace_size_in_bytes() &&
              scalar_plan.capture_safe() && !scalar_plan.workspace_size_in_bytes(),
          "Mul capture or workspace policy changed");
  require(!sdk::global_registry().can_prepare<TensorContract>(original, {x, b, x}, {}),
          "tensor Mul admitted exact output aliasing");

  tensor_plan.run(original, {x, b, y});
  scalar_plan.run(original, {x, x});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(original.stream)));
  require(out.read() == tensor_expected && input.read() == scalar_expected,
          "tensor or scalar Mul disagrees with the golden storage");
  input.reset(values);
  verify_single_kernel_graph(stream, moved_out, initial, tensor_expected,
                             [&] { tensor_plan.run(rebound, {u, b, v}); });
  verify_single_kernel_graph(stream, moved_input, values, scalar_expected,
                             [&] { scalar_plan.run(rebound, {u, u}); });

#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Mul::DefaultConfig(original.device.type());
  require(config.implementation_index() == 0 && Mul::CanMake(config, x, b, y) &&
              Mul::CanMake(config, x, -0.5, x),
          "legacy Mul changed slot or overload support");
  auto legacy_tensor = Mul::Make(config, x, b, y);
  auto legacy_scalar = Mul::Make(config, x, -0.5, x);
  require(legacy_tensor->capture_safe() && !legacy_tensor->workspace_size_in_bytes() &&
              legacy_scalar->capture_safe() && !legacy_scalar->workspace_size_in_bytes(),
          "legacy Mul capture or workspace policy changed");
  Handle handle;
  handle.set_stream(rebound.stream);
  moved_input.reset(values);
  verify_single_kernel_graph(stream, moved_out, initial, tensor_expected,
                             [&] { (*legacy_tensor)(handle, u, b, v); });
  verify_single_kernel_graph(stream, moved_input, values, scalar_expected,
                             [&] { (*legacy_scalar)(handle, u, -0.5, u); });
  moved_input.reset(values);
  bool rejected = false;
  try {
    (*legacy_scalar)(handle, u, -1.0, u);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected && moved_input.read() == values, "changed scalar coefficient wrote output");
  moved_out.reset(initial);
  Mul::Call(handle, config, u, b, v);
  Mul::Call(handle, config, u, -0.5, u);
  checked(cudaStreamSynchronize(stream));
  require(moved_out.read() == tensor_expected && moved_input.read() == scalar_expected,
          "legacy Mul Call changed tensor or scalar values");
#endif
  report_bits(out.read());
  report_bits(moved_input.read());
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const std::string physical = "lm.native.nvidia.mul.0:";
    const auto tensor_id = physical + TensorContract::hash;
    const auto scalar_id = physical + ScalarContract::hash;
#else
    const std::string tensor_id = "nvidia.cuda.mul";
    const std::string scalar_id = "nvidia.cuda.mul_scalar";
#endif
    require(registry.provider_ids<TensorContract>(device) == std::vector<std::string>{tensor_id} &&
                registry.provider_ids<ScalarContract>(device) == std::vector<std::string>{scalar_id},
            "unexpected NVIDIA Mul overload/provider selection");
#include "cases.inc"
#include "scalar_cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_graph(original, rebound);
    std::cout << "NVIDIA_MUL_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
