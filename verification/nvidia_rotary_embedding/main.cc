#include <infini/ops/build_config.h>
#include <infini/ops/contracts/rotary_embedding.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <iostream>
#include <optional>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::RotaryEmbedding;

struct Fixture {
  const std::vector<float> query_initial{1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6,
                                          2, 3, 4, 5, 6, 7,  8,  7,  6,  5,  4,  3};
  const std::vector<float> key_initial{1, 2, 3, 4, 5, 6, 2, 3, 4, 5, 6, 7};
  // Position 1 applies a split quarter turn to elements [1, 5).
  const std::vector<float> query_expected{1, -4, -5, 2, 3, 6, -1, 4, 5, -2, -3, -6,
                                           2,  3,  4, 5, 6, 7,  8,  7, 6,  5,  4,  3};
  const std::vector<float> key_expected{1, -4, -5, 2, 3, 6, 2, 3, 4, 5, 6, 7};
  const std::vector<float> cache_initial{1, 1, 0, 0, 0, 0, 1, 1};
  const std::array<std::int64_t, 2> position_initial{1, 0};
  Buffer query{query_initial}, key{key_initial}, cache{cache_initial};
  std::unique_ptr<void, decltype(&cudaFree)> positions{nullptr, cudaFree};

  Fixture() {
    void *data = nullptr;
    checked(cudaMalloc(&data, sizeof(position_initial)));
    positions.reset(data);
    checked(cudaMemcpy(data, position_initial.data(), sizeof(position_initial), cudaMemcpyHostToDevice));
  }
  Contract::Args args(Device device) const {
    return {Tensor(positions.get(), {2, 1}, DataType::kInt64, device),
            Tensor(query.data.get(), {2, 1, 2, 6}, DataType::kFloat32, device),
            Tensor(key.data.get(), {2, 1, 1, 6}, DataType::kFloat32, device),
            Tensor(cache.data.get(), {2, 4}, DataType::kFloat32, device)};
  }
  void reset() {
    query.reset(query_initial);
    key.reset(key_initial);
  }
  void verify(bool executed) const {
    std::array<std::int64_t, 2> actual{};
    checked(cudaMemcpy(actual.data(), positions.get(), sizeof(actual), cudaMemcpyDeviceToHost));
    require(actual == position_initial && cache.read() == cache_initial, "RoPE modified a read-only input");
    require(query.read() == (executed ? query_expected : query_initial) &&
                key.read() == (executed ? key_expected : key_initial),
            "RoPE mutated the wrong head or coordinate");
  }
};

template <class Invoke>
void capture(cudaStream_t stream, Fixture &rebound, Invoke invoke) {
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
  require(count == 1, "RoPE capture must contain one device node");
  cudaGraphNode_t node{};
  cudaGraphNodeType type{};
  checked(cudaGraphGetNodes(graph.graph, &node, &count));
  checked(cudaGraphNodeGetType(node, &type));
  require(type == cudaGraphNodeTypeKernel, "RoPE capture must be a kernel");
  checked(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
  for (int i = 0; i < 2; ++i) {
    rebound.reset();
    checked(cudaGraphLaunch(graph.executable, stream));
    checked(cudaStreamSynchronize(stream));
    rebound.verify(true);
  }
}
} // namespace

int main() {
  try {
    constexpr auto device_type = Device::Type::kNvidia;
    const auto ids = sdk::global_registry().provider_ids<Contract>(device_type);
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.rotary_embedding.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.rotary_embedding";
#endif
    require(ids == std::vector<std::string>{id}, "wrong packed RoPE provider ID");
    checked(cudaSetDevice(0));
    const Device device(device_type, 0);
    Stream first, second;
    Context prepare(device), replay(device);
    prepare.stream = first.handle;
    replay.stream = second.handle;
    Fixture original, rebound;
    const auto inputs = original.args(device), moved = rebound.args(device);
    const Contract::Attrs attrs{6, true, 1, false};
    auto plan = sdk::global_registry().prepare<Contract>(prepare, inputs, attrs);
    require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
            "RoPE plan capability changed");
    capture(second.handle, rebound, [&] { plan.run(replay, moved); });
    original.verify(false);
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto config = RotaryEmbedding::DefaultConfig(device_type);
    require(config.implementation_index() == 0 &&
                RotaryEmbedding::CanMake(config, inputs.positions, inputs.query, inputs.key,
                                         inputs.cos_sin_cache, 6, true, 1, false),
            "legacy RoPE slot or support changed");
    auto legacy = RotaryEmbedding::Make(config, inputs.positions, inputs.query, inputs.key,
                                        inputs.cos_sin_cache, 6, true, 1, false);
    require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
            "legacy RoPE plan capability changed");
    Handle handle;
    handle.set_stream(second.handle);
    capture(second.handle, rebound, [&] {
      // The legacy CUDA provider takes these attributes from Make.
      (*legacy)(handle, moved.positions, moved.query, moved.key, moved.cos_sin_cache,
                6, false, 0, true);
    });
    original.verify(false);
#endif
    std::cout << "NVIDIA_ROTARY_GRAPH_REBIND_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
