#include <infini/ops/build_config.h>
#include <infini/ops/contracts/add_v2.h>
#include <infini/ops/testing/binary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <iostream>
#include <string_view>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::AddV2;

void run_case(const Context &context, const testing::BinaryCase &fixture, double alpha) {
  const auto stream = static_cast<cudaStream_t>(context.stream);
  Buffer input(fixture.input), other(fixture.other), output(fixture.initial), rebound(fixture.initial);
  const auto make_view = [&](void *data, const Tensor::Shape &shape, const Tensor::Strides &strides) {
    return Tensor(data, shape, DataType::kFloat32, context.device, testing::suite_strides(shape, strides));
  };
  const auto a = make_view(input.data.get(), fixture.input_shape, fixture.input_strides);
  const auto b = make_view(other.data.get(), fixture.other_shape, fixture.other_strides);
  const auto y = make_view(output.data.get(), fixture.output_shape, fixture.output_strides);
  const auto z = make_view(rebound.data.get(), fixture.output_shape, fixture.output_strides);
  auto plan = functional::prepare_add_v2(context, a, b, y, {alpha});
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0, "wrong AddV2 plan capabilities");
  plan.call(context, {a, b, y});
  checked(cudaStreamSynchronize(stream));
  const auto values = output.read();
  require(values == fixture.expected, "AddV2 eager output differs from shared golden");
  verify_single_kernel_graph(stream, rebound, fixture.initial, values,
                             [&] { plan.call(context, {a, b, z}); });
  const auto alias = make_view(input.data.get(), fixture.output_shape, fixture.output_strides);
  require(!sdk::global_registry().can_prepare<Contract>(context, {a, b, alias}, {alpha}),
          "NVIDIA AddV2 accepted an aliased output");
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Add::DefaultConfig(context.device.type());
  require(config.implementation_index() == 0 && Add::CanMake(config, a, b, alpha, y),
          "legacy NVIDIA Add slot or support changed");
  Handle handle;
  handle.set_stream(context.stream);
  output.reset(fixture.initial);
  Add::Call(handle, config, a, b, alpha, y);
  checked(cudaStreamSynchronize(stream));
  require(output.read() == values, "legacy Add Call differs");
  auto instance = Add::Make(config, a, b, alpha, y);
  require(instance->capture_safe() && instance->workspace_size_in_bytes() == 0,
          "legacy Add prepared capability changed");
  verify_single_kernel_graph(stream, rebound, fixture.initial, values,
                             [&] { (*instance)(handle, a, b, alpha, z); });
  if (alpha == 1.0) {
    require(Add::CanMake(config, a, b, y), "legacy default-alpha support changed");
    auto short_instance = Add::Make(config, a, b, y);
    verify_single_kernel_graph(stream, rebound, fixture.initial, values,
                               [&] { (*short_instance)(handle, a, b, z); });
  }
  std::cout << "LEGACY_ADD_SLOT_0_MATCH\n";
#endif
  require(input.read() == fixture.input && other.read() == fixture.other, "Add changed a read-only input");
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
    constexpr auto device = Device::Type::kNvidia;
    const auto ids = sdk::global_registry().provider_ids<Contract>(device);
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.add.0:") + Contract::hash;
    require(Add::active_implementation_indices(device) == std::vector<std::size_t>{0},
            "legacy NVIDIA Add slot list changed");
#else
    const std::string id = "nvidia.cuda.add_v2";
#endif
    require(ids == std::vector<std::string>{id}, "wrong NVIDIA AddV2 provider ID");
    std::cout << "PROVIDER " << id << '\n';
    if (argc == 2 && std::string_view(argv[1]) == "--registry")
      return 0;
    require(argc == 2 && std::string_view(argv[1]) == "--device", "select --registry or --device");
    checked(cudaSetDevice(0));
    Context context{Device(device, 0)};
    Stream stream;
    context.stream = stream.handle;
#include "cases.inc"
    std::cout << "NVIDIA_ADD_DEVICE_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
