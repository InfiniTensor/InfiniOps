#include <infini/ops/build_config.h>
#include <infini/ops/contracts/convolution.h>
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
using Contract = contracts::Convolution;
using Values = std::vector<float>;

struct Bindings {
  explicit Bindings(Device device)
      : args{Tensor(input.data.get(), {1, 2, 3}, DataType::kFloat32, device),
             Tensor(weight.data.get(), {2, 1, 2}, DataType::kFloat32, device),
             Tensor(bias.data.get(), {2}, DataType::kFloat32, device),
             Tensor(out.data.get(), {1, 2, 2}, DataType::kFloat32, device, {8, 4, 1})} {}

  const Values initial_out{-37, -37, 93, 94, -37, -37, 95};
  Buffer input{{1, 2, 3, 4, 5, 6, 96}}, weight{{2, 1, 1, -1, 97}}, bias{{1, 3, 98}};
  Buffer out{initial_out};
  Contract::Args args;
};

template <class Invoke>
void verify_live_graph(cudaStream_t stream, Bindings &moved, Invoke invoke) {
  Graph graph;
  capture_kernel_graph(graph, stream, 1, invoke);
  const auto replay = [&](const Values &input, const Values &bias, const Values &expected) {
    moved.input.reset(input);
    moved.bias.reset(bias);
    moved.out.reset(moved.initial_out);
    checked(cudaGraphLaunch(graph.executable, stream));
    checked(cudaStreamSynchronize(stream));
    require(moved.out.read() == expected, "convolution graph changed output or padded storage");
    require(moved.input.read() == input && moved.bias.read() == bias &&
                moved.weight.read() == Values{2, 1, 1, -1, 97},
            "convolution graph modified an input");
  };
  replay({1, 2, 3, 4, 5, 6, 96}, {1, 3, 98}, {5, 8, 93, 94, 2, 2, 95});
  replay({3, 2, 1, 6, 5, 4, 96}, {2, 4, 98}, {10, 7, 93, 94, 5, 5, 95});
}

void verify_rebind(const Context &original, const Context &rebound) {
  Bindings first(original.device), moved(rebound.device);
  const Contract::Attrs attrs{{1}, {0}, {1}, 2};
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Contract>(original, first.args, attrs);
  require(plan.capture_safe() && !plan.workspace_size_in_bytes(),
          "typed convolution changed prepared Graph or workspace policy");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_live_graph(stream, moved, [&] { plan.run(rebound, moved.args); });
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto &a = first.args, &b = moved.args;
  const std::vector<std::int64_t> output_padding{0};
  const auto config = Convolution::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  require(Convolution::CanMake(config, a.input, a.weight, a.bias, attrs.stride, attrs.padding,
                               attrs.dilation, false, output_padding, attrs.groups, a.out) &&
              Convolution::CanMake(slot, a.input, a.weight, a.bias, attrs.stride, attrs.padding,
                                   attrs.dilation, false, output_padding, attrs.groups, a.out),
          "legacy convolution changed default or slot-zero support");
  auto legacy = Convolution::Make(slot, a.input, a.weight, a.bias, attrs.stride, attrs.padding,
                                  attrs.dilation, false, output_padding, attrs.groups, a.out);
  require(legacy->capture_safe() && !legacy->workspace_size_in_bytes(),
          "legacy convolution changed prepared Graph or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_live_graph(stream, moved, [&] {
    (*legacy)(handle, b.input, b.weight, b.bias, attrs.stride, attrs.padding,
               attrs.dilation, false, output_padding, attrs.groups, b.out);
  });
  const auto expected = moved.out.read();
  moved.out.reset(moved.initial_out);
  Convolution::Call(handle, config, b.input, b.weight, b.bias, attrs.stride, attrs.padding,
                    attrs.dilation, false, output_padding, attrs.groups, b.out);
  checked(cudaStreamSynchronize(stream));
  require(moved.out.read() == expected, "legacy convolution Call changed the output");
#endif
  require(first.out.read() == first.initial_out, "convolution Graph wrote to its original binding");
  std::cout << "BITS";
  for (auto value : moved.out.read()) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.convolution.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.convolution";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA grouped convolution provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_rebind(original, rebound);
    std::cout << "NVIDIA_CONVOLUTION_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
