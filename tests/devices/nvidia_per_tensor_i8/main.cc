#include <infini/ops/build_config.h>
#include <infini/ops/contracts/per_tensor_dequant_i8.h>
#include <infini/ops/contracts/per_tensor_quant_i8.h>
#include <infini/ops/testing/tensor_cases.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Quant = contracts::PerTensorQuantI8;
using Dequant = contracts::PerTensorDequantI8;

struct Bindings {
  Bindings(Device device, const std::vector<float> &values)
      : input(values), output(initial_output), packed(testing::nvidia_suite::buffer(initial_packed)),
        x(input.data.get(), {2, 2}, DataType::kFloat32, device, {3, 1}),
        q(packed.get(), {2, 2}, DataType::kInt8, device, {3, 1}),
        s(scale.data.get(), {1}, DataType::kFloat32, device),
        y(output.data.get(), {2, 2}, DataType::kFloat32, device, {3, 1}) {}

  std::vector<std::int8_t> read_packed() const {
    auto result = initial_packed;
    testing::nvidia_suite::download(packed.get(), result);
    return result;
  }

  const std::vector<float> initial_output = std::vector<float>(6, -37.F);
  const std::vector<std::int8_t> initial_packed = std::vector<std::int8_t>(6, -99);
  Buffer input, output, scale{{0.5F}};
  decltype(testing::nvidia_suite::buffer(initial_packed)) packed;
  Tensor x, q, s, y;
};

template <class Invoke>
void verify_dynamic_graph(cudaStream_t stream, Bindings &bound, Invoke invoke) {
  bound.scale.reset({0.5F});
  Graph graph;
  checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  try {
    invoke();
  } catch (...) {
    cudaStreamEndCapture(stream, &graph.graph);
    throw;
  }
  checked(cudaStreamEndCapture(stream, &graph.graph));
  std::size_t count = 0;
  checked(cudaGraphGetNodes(graph.graph, nullptr, &count));
  require(count == 3, "dynamic quantization and dequantization must capture three device nodes");
  std::vector<cudaGraphNode_t> nodes(count);
  checked(cudaGraphGetNodes(graph.graph, nodes.data(), &count));
  for (auto node : nodes) {
    cudaGraphNodeType type{};
    checked(cudaGraphNodeGetType(node, &type));
    require(type == cudaGraphNodeTypeKernel, "INT8 conversion unexpectedly added a host graph node");
  }
  checked(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
  const auto replay = [&](const std::vector<float> &x,
                          const std::vector<std::int8_t> &packed,
                          const std::vector<float> &y) {
    bound.input.reset(x);
    checked(cudaGraphLaunch(graph.executable, stream));
    checked(cudaStreamSynchronize(stream));
    require(bound.scale.read() == std::vector<float>{2.F}, "dynamic scale changed its persistent maximum");
    require(bound.input.read() == x && bound.read_packed() == packed && bound.output.read() == y,
            "INT8 graph changed packed values, output guards or read-only input");
  };
  replay({254, -3, 99, 1, -127, 98}, {127, -2, -99, 1, -64, -99}, {254, -4, -37, 2, -128, -37});
  replay({-1, 7, 17, -9, 3, 19}, {-1, 4, -99, -5, 2, -99}, {-2, 8, -37, -10, 4, -37});
}

void verify_graph(const Context &original, const Context &rebound) {
  const std::vector<float> preparation_input{3, 8, 93, 4, 7, 94};
  Bindings first(original.device, preparation_input), moved(rebound.device, preparation_input);
  auto quant = functional::prepare_per_tensor_quant_i8(original, first.x, first.q, first.s, {false});
  auto dequant = functional::prepare_per_tensor_dequant_i8(original, first.y, first.q, first.s);
  require(quant.capture_safe() && dequant.capture_safe() &&
              !quant.workspace_size_in_bytes() && !dequant.workspace_size_in_bytes(),
          "typed INT8 conversion changed capture or workspace policy");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_dynamic_graph(stream, moved, [&] {
    quant.run(rebound, {moved.x, moved.q, moved.s});
    dequant.run(rebound, {moved.y, moved.q, moved.s});
  });
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto quant_default = PerTensorQuantI8::DefaultConfig(original.device.type());
  const auto dequant_default = PerTensorDequantI8::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  const std::optional<Tensor> none, forbidden_zero(first.s);
  require(quant_default.implementation_index() == Config::kAutomaticImplementation &&
              dequant_default.implementation_index() == Config::kAutomaticImplementation &&
              PerTensorQuantI8::CanMake(slot, first.x, first.q, first.s, none, false) &&
              PerTensorDequantI8::CanMake(slot, first.y, first.q, first.s, none) &&
              !PerTensorQuantI8::CanMake(slot, first.x, first.q, first.s, forbidden_zero, false) &&
              !PerTensorDequantI8::CanMake(slot, first.y, first.q, first.s, forbidden_zero),
          "legacy INT8 conversion changed slot selection or zero-point support");
  auto old_quant = PerTensorQuantI8::Make(slot, first.x, first.q, first.s, none, false);
  auto old_dequant = PerTensorDequantI8::Make(slot, first.y, first.q, first.s, none);
  require(old_quant->capture_safe() && old_dequant->capture_safe() &&
              !old_quant->workspace_size_in_bytes() && !old_dequant->workspace_size_in_bytes(),
          "legacy INT8 conversion changed capture or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_dynamic_graph(stream, moved, [&] {
    (*old_quant)(handle, moved.x, moved.q, moved.s, none, false);
    (*old_dequant)(handle, moved.y, moved.q, moved.s, none);
  });
  bool static_change_rejected = false;
  try {
    (*old_quant)(handle, moved.x, moved.q, moved.s, none, true);
  } catch (const std::invalid_argument &) {
    static_change_rejected = true;
  }
  require(static_change_rejected, "legacy quantization accepted a changed scaling mode");
  PerTensorQuantI8::Call(handle, quant_default, moved.x, moved.q, moved.s, none, true);
  PerTensorDequantI8::Call(handle, dequant_default, moved.y, moved.q, moved.s, none);
  checked(cudaStreamSynchronize(stream));
  require(moved.output.read() == std::vector<float>{-2, 8, -37, -10, 4, -37},
          "legacy static Call changed the conversion output");
#endif
  require(first.input.read() == preparation_input && first.scale.read() == std::vector<float>{0.5F} &&
              first.read_packed() == first.initial_packed && first.output.read() == first.initial_output,
          "INT8 Graph wrote to an obsolete binding");
  std::cout << "BITS scale " << moved.scale.read().front() << " packed";
  for (auto value : moved.read_packed())
    std::cout << ' ' << static_cast<int>(value);
  for (auto value : moved.output.read())
    std::cout << ' ' << value;
  std::cout << '\n';
}

template <class Contract>
void verify_provider(const sdk::Registry &registry, const char *name) {
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto id = std::string("lm.native.nvidia.") + name + ".0:" + Contract::hash;
#else
  const auto id = std::string("nvidia.cuda.") + name;
#endif
  require(registry.provider_ids<Contract>(Device::Type::kNvidia) == std::vector<std::string>{id},
          "unexpected NVIDIA per-tensor INT8 provider");
}
} // namespace

int main() {
  try {
    const auto device = Device(Device::Type::kNvidia, 0);
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
    verify_provider<Quant>(registry, "per_tensor_quant_i8");
    verify_provider<Dequant>(registry, "per_tensor_dequant_i8");
#include "per_tensor_quant_i8_cases.inc"
#include "per_tensor_dequant_i8_cases.inc"
    Stream first, second;
    Context original(device), rebound(device);
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_graph(original, rebound);
    std::cout << "NVIDIA_PER_TENSOR_I8_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
