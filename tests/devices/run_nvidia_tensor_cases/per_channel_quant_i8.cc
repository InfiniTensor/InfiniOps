#include <infini/ops/build_config.h>
#include <infini/ops/contracts/per_channel_quant_i8.h>
#include <infini/ops/testing/tensor_cases.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::PerChannelQuantI8;

struct Bindings {
  Bindings(Device device, const std::vector<float> &values)
      : input(values), scale(initial_scale), packed(testing::nvidia_suite::buffer(initial_packed)),
        x(input.data.get(), {2, 2}, DataType::kFloat32, device),
        q(packed.get(), {2, 2}, DataType::kInt8, device),
        s(scale.data.get(), {2, 1}, DataType::kFloat32, device) {}

  std::vector<std::int8_t> read_packed() const {
    auto result = initial_packed;
    testing::nvidia_suite::download(packed.get(), result);
    return result;
  }

  const std::vector<float> initial_scale{93, 94, 95};
  const std::vector<std::int8_t> initial_packed{-99, -99, -99, -99, -99};
  Buffer input, scale;
  decltype(testing::nvidia_suite::buffer(initial_packed)) packed;
  Tensor x, q, s;
};

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> preparation_input{5, 7, 9, 13, 91};
  const std::vector<float> data{-254, 5, 0, 0, 91}, updated{-508, 10, 127, -64, 91};
  const std::vector<float> initial_expected{2, 1e-8F, 95}, updated_expected{4, 1, 95};
  const std::vector<std::int8_t> first_packed{-127, 3, 0, 0, -99};
  const std::vector<std::int8_t> updated_packed{-127, 3, 127, -64, -99};
  Bindings first(original.device, preparation_input), moved(rebound.device, data);
  const Tensor strided(moved.input.data.get(), {2, 2}, DataType::kFloat32, rebound.device, {3, 1});
  const auto &registry = sdk::global_registry();
  require(!registry.can_prepare<Contract>(rebound, {strided, moved.q, moved.s}, {}),
          "per-channel INT8 lost its pinned layout restriction");
  auto plan = functional::prepare_per_channel_quant_i8(original, first.x, first.q, first.s);
  require(plan.capture_safe() && !plan.workspace_size_in_bytes(),
          "typed per-channel INT8 changed capture or workspace policy");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  const auto execute = [&] { plan.run(rebound, {moved.x, moved.q, moved.s}); };
  verify_single_kernel_graph(stream, moved.scale, moved.initial_scale, initial_expected, execute);
  require(moved.read_packed() == first_packed && moved.input.read() == data,
          "per-channel INT8 changed the zero-row codes or input");
  moved.input.reset(updated);
  verify_single_kernel_graph(stream, moved.scale, moved.initial_scale, updated_expected, execute);
  require(moved.read_packed() == updated_packed, "per-channel INT8 changed rounding or guards");
#if INFINIOPS_ENABLE_LM_COMPAT
  Config slot;
  slot.set_implementation_index(0);
  const auto config = PerChannelQuantI8::DefaultConfig(original.device.type());
  require(config.implementation_index() == Config::kAutomaticImplementation &&
              PerChannelQuantI8::CanMake(slot, first.x, first.q, first.s) &&
              !PerChannelQuantI8::CanMake(slot, strided, moved.q, moved.s),
          "legacy per-channel INT8 changed slot or support");
  auto legacy = PerChannelQuantI8::Make(slot, first.x, first.q, first.s);
  require(legacy->capture_safe() && !legacy->workspace_size_in_bytes(),
          "legacy per-channel INT8 changed capture or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_single_kernel_graph(stream, moved.scale, moved.initial_scale, updated_expected,
                             [&] { (*legacy)(handle, moved.x, moved.q, moved.s); });
  require(moved.read_packed() == updated_packed, "legacy per-channel INT8 changed prepared codes");
  moved.input.reset(data);
  PerChannelQuantI8::Call(handle, config, moved.x, moved.q, moved.s);
  checked(cudaStreamSynchronize(stream));
  require(moved.read_packed() == first_packed && moved.scale.read() == initial_expected,
          "legacy per-channel INT8 changed Call scale or codes");
  moved.input.reset(updated);
  execute();
  checked(cudaStreamSynchronize(stream));
#endif
  require(first.input.read() == preparation_input && first.scale.read() == first.initial_scale &&
              first.read_packed() == first.initial_packed,
          "per-channel INT8 Graph wrote to its original binding");
  require(moved.input.read() == updated && moved.read_packed() == updated_packed &&
              moved.scale.read() == updated_expected,
          "per-channel INT8 changed final scale, padding, or packed data");
  std::cout << "BITS";
  for (float scale : moved.scale.read()) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &scale, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec;
  for (auto value : moved.read_packed())
    std::cout << ' ' << static_cast<int>(value);
  std::cout << '\n';
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.per_channel_quant_i8.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.per_channel_quant_i8";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA per-channel INT8 provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_graph(original, rebound);
    std::cout << "NVIDIA_PER_CHANNEL_QUANT_I8_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
