#include <infini/ops/build_config.h>
#include <infini/ops/contracts/silu_and_mul.h>
#include <infini/ops/testing/unary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::SiluAndMul;

using namespace infini::ops::verification::cuda_fixture;

void run_case(const Context &context, const testing::UnaryCase &fixture) {
  auto stream = static_cast<cudaStream_t>(context.stream);
  Buffer input(fixture.input), output(fixture.initial), rebound(fixture.initial);
  const Tensor x(input.data.get(), fixture.input_shape, DataType::kFloat32, context.device,
                 testing::suite_strides(fixture.input_shape, fixture.input_strides));
  const auto output_strides = testing::suite_strides(fixture.output_shape, fixture.output_strides);
  const Tensor y(output.data.get(), fixture.output_shape, DataType::kFloat32, context.device, output_strides);
  const Tensor z(rebound.data.get(), fixture.output_shape, DataType::kFloat32, context.device, output_strides);

  auto plan = functional::prepare_silu_and_mul(context, x, y);
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "unexpected packed SiLU plan capability");
  plan.call(context, {x, y});
  checked(cudaStreamSynchronize(stream));
  const auto values = output.read();
  testing::check_unary_storage(fixture, input.read(), values);
  if (y.numel()) {
    verify_single_kernel_graph(stream, rebound, fixture.initial, values, [&] { plan.call(context, {x, z}); });
    testing::check_unary_storage(fixture, input.read(), rebound.read());
  }
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = SiluAndMul::DefaultConfig(context.device.type());
  require(config.implementation_index() == 0 && SiluAndMul::CanMake(config, x, y),
          "legacy SiLU default or preparation capability changed");
  Handle handle;
  handle.set_stream(context.stream);
  checked(cudaMemcpy(output.data.get(), fixture.initial.data(), output.bytes(), cudaMemcpyHostToDevice));
  SiluAndMul::Call(handle, config, x, y);
  checked(cudaStreamSynchronize(stream));
  const auto legacy_values = output.read();
  require(std::memcmp(legacy_values.data(), values.data(), output.bytes()) == 0,
          "legacy immediate call differs from the modern Plan");
  auto instance = SiluAndMul::Make(config, x, y);
  require(instance->capture_safe() && instance->workspace_size_in_bytes() == 0,
          "legacy prepared SiLU capability changed");
  if (y.numel())
    verify_single_kernel_graph(stream, rebound, fixture.initial, values, [&] { (*instance)(handle, x, z); });
  testing::check_unary_storage(fixture, input.read(), rebound.read());
  std::cout << "LEGACY_SLOT_0_MATCH\n";
#endif
  std::cout << "BITS";
  for (float value : values) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    constexpr auto nvidia = Device::Type::kNvidia;
    const auto ids = sdk::global_registry().provider_ids<Contract>(nvidia);
    require(ids.size() == 1, "expected one NVIDIA packed SiLU implementation");
#if INFINIOPS_ENABLE_LM_COMPAT
    require(SiluAndMul::active_implementation_indices(nvidia) == std::vector<std::size_t>{0},
            "legacy SiLU slot list changed");
    require(ids.front() == std::string("lm.native.nvidia.silu_and_mul.0:") + Contract::hash,
            "fixed LM modern SiLU provider ID changed");
#endif
    std::cout << "PROVIDER " << ids.front() << '\n';
    if (argc == 2 && std::string_view(argv[1]) == "--registry")
      return 0;
    require(argc == 2 && std::string_view(argv[1]) == "--device", "select --registry or --device");
    checked(cudaSetDevice(0));
    Context context{Device(nvidia, 0)};
    Stream stream;
    context.stream = stream.handle;
#include "cases.inc"
    std::cout << "NVIDIA_SILU_DEVICE_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
