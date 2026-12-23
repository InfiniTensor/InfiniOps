#include <infini/ops/build_config.h>
#include <infini/ops/contracts/reshape_and_cache_flash.h>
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
using Contract = contracts::ReshapeAndCacheFlash;

struct Bindings {
  explicit Bindings(Device device)
      : key(input_key), value(input_value), key_cache(initial_cache), value_cache(initial_cache),
        slots(testing::nvidia_suite::buffer(std::vector<std::int64_t>{-1, -1, -1, 99})),
        k(key.data.get(), {3, 1, 2}, DataType::kFloat32, device),
        v(value.data.get(), {3, 1, 2}, DataType::kFloat32, device),
        map(slots.get(), {3}, DataType::kInt64, device),
        kc(key_cache.data.get(), {2, 2, 1, 2}, DataType::kFloat32, device),
        vc(value_cache.data.get(), {2, 2, 1, 2}, DataType::kFloat32, device) {}

  void set_slots(const std::vector<std::int64_t> &values) {
    require(values.size() == 4, "KV slot fixture must preserve its guard");
    checked(cudaMemcpy(slots.get(), values.data(), values.size() * sizeof(values[0]), cudaMemcpyHostToDevice));
  }

  const std::vector<float> initial_cache{ -37, -37, -37, -37, -37, -37, -37, -37, 95 };
  const std::vector<float> input_key{1, 2, 3, 4, 5, 6};
  const std::vector<float> input_value{11, 12, 13, 14, 15, 16};
  Buffer key, value, key_cache, value_cache;
  decltype(testing::nvidia_suite::buffer(std::vector<std::int64_t>{})) slots;
  Tensor k, v, map, kc, vc;
};

template <class Invoke>
void verify_live_graph(cudaStream_t stream, Bindings &moved, Invoke invoke) {
  moved.key.reset(moved.input_key);
  moved.value.reset(moved.input_value);
  moved.key_cache.reset(moved.initial_cache);
  moved.value_cache.reset(moved.initial_cache);
  moved.set_slots({-1, -1, -1, 99});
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
  require(count == 1, "KV cache write graph should contain one node");
  cudaGraphNode_t node{};
  cudaGraphNodeType type{};
  checked(cudaGraphGetNodes(graph.graph, &node, &count));
  checked(cudaGraphNodeGetType(node, &type));
  require(type == cudaGraphNodeTypeKernel, "KV cache write graph node must be a device kernel");
  checked(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
  const auto replay = [&](const std::vector<std::int64_t> &slots,
                          const std::vector<float> &expected_key, const std::vector<float> &expected_value) {
    moved.set_slots(slots);
    checked(cudaGraphLaunch(graph.executable, stream));
    checked(cudaStreamSynchronize(stream));
    require(moved.key_cache.read() == expected_key && moved.value_cache.read() == expected_value,
            "KV cache graph changed slots, preserved pages or guards");
    auto observed = slots;
    testing::nvidia_suite::download(moved.slots.get(), observed);
    require(observed == slots, "KV cache write modified slot mapping");
  };
  replay({3, -1, 0, 99}, {5, 6, -37, -37, -37, -37, 1, 2, 95},
                        {15, 16, -37, -37, -37, -37, 11, 12, 95});
  const std::vector<float> key{7, 8, 9, 10, 11, 12}, value{17, 18, 19, 20, 21, 22};
  moved.key.reset(key);
  moved.value.reset(value);
  replay({1, 2, -1, 99}, {5, 6, 7, 8, 9, 10, 1, 2, 95},
                        {15, 16, 17, 18, 19, 20, 11, 12, 95});
  require(moved.key.read() == key && moved.value.read() == value,
          "KV cache write modified key or value input");
}

void verify_rebind(const Context &original, const Context &rebound) {
  Bindings first(original.device), moved(rebound.device);
  auto plan = functional::prepare_reshape_and_cache_flash(original, first.k, first.v, first.map,
                                                        first.kc, first.vc);
  require(plan.capture_safe() && !plan.workspace_size_in_bytes(),
          "typed KV write changed capture or workspace policy");
  const auto &registry = sdk::global_registry();
  require(!registry.can_prepare<Contract>(original, {first.k, first.v, first.map, first.kc, first.kc}, {}),
          "typed KV write accepted overlapping key and value caches");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_live_graph(stream, moved, [&] {
    plan.run(rebound, {moved.k, moved.v, moved.map, moved.kc, moved.vc});
  });
#if INFINIOPS_ENABLE_LM_COMPAT
  const Tensor scale(nullptr, {1}, DataType::kFloat32, original.device);
  Config slot;
  slot.set_implementation_index(0);
  const auto automatic = ReshapeAndCacheFlash::DefaultConfig(original.device.type());
  require(ReshapeAndCacheFlash::CanMake(slot, first.k, first.v, first.map, scale, scale,
                                      "auto", first.kc, first.vc) &&
              ReshapeAndCacheFlash::CanMake(automatic, first.k, first.v, first.map, scale, scale,
                                          "auto", first.kc, first.vc) &&
              !ReshapeAndCacheFlash::CanMake(slot, first.k, first.v, first.map, scale, scale,
                                           "int8", first.kc, first.vc),
          "legacy KV write changed slot, scale metadata or cache mode support");
  auto old = ReshapeAndCacheFlash::Make(slot, first.k, first.v, first.map, scale, scale,
                                        "auto", first.kc, first.vc);
  require(old->capture_safe() && !old->workspace_size_in_bytes(),
          "legacy KV write changed capture or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_live_graph(stream, moved, [&] {
    (*old)(handle, moved.k, moved.v, moved.map, scale, scale, "auto", moved.kc, moved.vc);
  });
  const auto expected_key = moved.key_cache.read();
  const auto expected_value = moved.value_cache.read();
  ReshapeAndCacheFlash::Call(handle, automatic, moved.k, moved.v, moved.map, scale, scale,
                             "auto", moved.kc, moved.vc);
  checked(cudaStreamSynchronize(stream));
  require(moved.key_cache.read() == expected_key && moved.value_cache.read() == expected_value,
          "legacy KV write Call disagrees with its prepared path");
#endif
  require(first.key_cache.read() == first.initial_cache && first.value_cache.read() == first.initial_cache,
          "KV cache graph modified an obsolete cache binding");
  for (const auto *cache : {&moved.key_cache, &moved.value_cache}) {
    std::cout << "BITS";
    for (auto value : cache->read()) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, &value, sizeof(bits));
      std::cout << ' ' << std::hex << bits;
    }
    std::cout << std::dec << '\n';
  }
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.reshape_and_cache_flash.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.reshape_and_cache_flash";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA KV cache write provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_rebind(original, rebound);
    std::cout << "NVIDIA_RESHAPE_AND_CACHE_FLASH_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
