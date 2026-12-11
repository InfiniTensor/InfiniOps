#include <infini/ops/build_config.h>
#include <infini/ops/contracts/i8_gemm.h>
#include <infini/ops/testing/tensor_cases.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::I8Gemm;

template <class Invoke>
void verify_graph(cudaStream_t stream, Buffer &out, const std::vector<float> &initial,
                  const std::vector<float> &expected, Invoke invoke) {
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
  std::vector<cudaGraphNode_t> nodes(count);
  checked(cudaGraphGetNodes(graph.graph, nodes.data(), &count));
  std::size_t kernels = 0;
  for (auto node : nodes) {
    cudaGraphNodeType kind{};
    checked(cudaGraphNodeGetType(node, &kind));
    require(kind != cudaGraphNodeTypeHost, "INT8 GEMM capture added a host callback");
    kernels += kind == cudaGraphNodeTypeKernel;
  }
  require(kernels >= 2, "Graph must include cuBLAS and the CUDA epilogue");
  checked(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
  for (int replay = 0; replay < 2; ++replay) {
    out.reset(initial);
    checked(cudaGraphLaunch(graph.executable, stream));
    checked(cudaStreamSynchronize(stream));
    require(out.read() == expected, "INT8 GEMM graph changed scaled result or guard");
  }
}

void verify_workspace_and_rebind(Context &original, Context &rebound) {
  const std::vector<float> initial(5, -37.F), expected{1.5F, 2, 19, 66, -37};
  Buffer old_out(initial), new_out(initial), a_scale({0.5F}), b_scale({1, 2, 4, 8});
  Buffer bias_buffer({1, -2, 1, 2});
  const std::vector<std::int8_t> a_data{1, 2, 3, 4};
  const std::vector<std::int8_t> b_data{1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 0, 0, 0, 0, 4};
  auto a_storage = testing::nvidia_suite::buffer(a_data);
  auto b_storage = testing::nvidia_suite::buffer(b_data);
  const Tensor c(old_out.data.get(), {1, 4}, DataType::kFloat32, original.device);
  const Tensor v(new_out.data.get(), {1, 4}, DataType::kFloat32, rebound.device);
  const Tensor a(a_storage.get(), {1, 4}, DataType::kInt8, original.device);
  const Tensor b(b_storage.get(), {4, 4}, DataType::kInt8, original.device, {1, 4});
  const Tensor row_major_b(b_storage.get(), {4, 4}, DataType::kInt8, original.device);
  const Tensor as(a_scale.data.get(), {1, 1}, DataType::kFloat32, original.device);
  const Tensor bs(b_scale.data.get(), {4, 1}, DataType::kFloat32, original.device);
  const std::optional<Tensor> bias{Tensor(bias_buffer.data.get(), {1, 4},
                                          DataType::kFloat32, original.device)};
  auto plan = functional::prepare_i8_gemm(original, c, a, as, b, bs, bias);
  const auto bytes = plan.workspace_size_in_bytes();
  require(plan.capture_safe() && bytes == 4 * 1024 * 1024 + 256,
          "INT8 GEMM changed capture policy or workspace size");
  require(!sdk::global_registry().can_prepare<Contract>(original, {c, a, as, row_major_b, bs, bias}, {}),
          "INT8 GEMM admitted row-major weights");
  void *raw = nullptr;
  checked(cudaMalloc(&raw, bytes + 1));
  const std::unique_ptr<void, decltype(&cudaFree)> workspace(raw, cudaFree);
  original.workspace_size_in_bytes = rebound.workspace_size_in_bytes = bytes;
  original.workspace = rebound.workspace = workspace.get();

  const Tensor alias(workspace.get(), {1, 4}, DataType::kFloat32, rebound.device);
  const auto reject = [&](const Tensor &target) {
    bool rejected = false;
    try {
      plan.run(rebound, {target, a, as, b, bs, bias});
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected && new_out.read() == initial, "invalid workspace admitted or wrote result");
  };
  reject(alias);
  rebound.workspace = static_cast<char *>(workspace.get()) + 1;
  reject(v);
  rebound.workspace = workspace.get();
  plan.run(original, {c, a, as, b, bs, bias});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(original.stream)));
  require(old_out.read() == expected, "INT8 GEMM eager output disagrees with the oracle");
  old_out.reset(initial);

  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_graph(stream, new_out, initial, expected, [&] { plan.run(rebound, {v, a, as, b, bs, bias}); });
#if INFINIOPS_ENABLE_LM_COMPAT
  Config slot;
  slot.set_implementation_index(0);
  const auto config = I8Gemm::DefaultConfig(original.device.type());
  require(config.implementation_index() == Config::kAutomaticImplementation &&
              I8Gemm::CanMake(slot, c, a, as, b, bs, bias) &&
              !I8Gemm::CanMake(slot, c, a, as, row_major_b, bs, bias),
          "legacy INT8 GEMM changed slot or matrix layout support");
  auto legacy = I8Gemm::Make(slot, c, a, as, b, bs, bias);
  require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == bytes,
          "legacy INT8 GEMM changed capture policy or workspace size");
  Handle handle;
  handle.set_stream(rebound.stream);
  handle.set_workspace(rebound.workspace);
  handle.set_workspace_size_in_bytes(bytes);
  verify_graph(stream, new_out, initial, expected, [&] { (*legacy)(handle, v, a, as, b, bs, bias); });
  new_out.reset(initial);
  I8Gemm::Call(handle, config, v, a, as, b, bs, bias);
  checked(cudaStreamSynchronize(stream));
  require(new_out.read() == expected, "legacy INT8 GEMM Call changed output");
#endif
  require(old_out.read() == initial, "rebound INT8 GEMM wrote to its original output");
  std::cout << "BITS";
  for (auto value : new_out.read()) {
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
    const auto id = std::string("lm.native.nvidia.i8_gemm.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cublas.i8_gemm";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA INT8 GEMM provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_workspace_and_rebind(original, rebound);
    std::cout << "NVIDIA_I8_GEMM_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
