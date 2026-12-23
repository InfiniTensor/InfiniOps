#include <infini/ops/build_config.h>
#include <infini/ops/contracts/moe_align_block_size.h>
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
using Contract = contracts::MoeAlignBlockSize;
using Values = std::vector<std::int32_t>;

struct IntBuffer {
  explicit IntBuffer(const Values &values)
      : initial(values), storage(testing::nvidia_suite::buffer(values)) {}

  void reset(const Values &values) {
    require(values.size() == initial.size(), "wrong MoE fixture storage");
    checked(cudaMemcpy(storage.get(), values.data(), values.size() * sizeof(values[0]),
                       cudaMemcpyHostToDevice));
  }

  Values read() const {
    auto result = initial;
    testing::nvidia_suite::download(storage.get(), result);
    return result;
  }

  const Values initial;
  decltype(testing::nvidia_suite::buffer(initial)) storage;
};

struct Bindings {
  explicit Bindings(Device device)
      : args{view(ids, {2, 3}, device), view(map, {4}, device),
             view(sorted, {8}, device), view(experts, {4}, device), view(count, {1}, device)} {}

  static Tensor view(const IntBuffer &buffer, const Tensor::Shape &shape, Device device) {
    return Tensor(buffer.storage.get(), shape, DataType::kInt32, device);
  }

  IntBuffer ids{{2, 0, 1, 1, -1, 3, 91}}, map{{1, 0, -1, 1, 92}};
  IntBuffer sorted{{-37, -37, -37, -37, -37, -37, -37, -37, 93}};
  IntBuffer experts{{-37, -37, -37, -37, 94}}, count{{-37, 95}};
  Contract::Args args;
};

template <class Invoke>
void verify_live_graph(cudaStream_t stream, Bindings &moved, Invoke invoke) {
  moved.ids.reset(moved.ids.initial);
  moved.map.reset(moved.map.initial);
  moved.sorted.reset(moved.sorted.initial);
  moved.experts.reset(moved.experts.initial);
  moved.count.reset(moved.count.initial);
  Graph graph;
  capture_kernel_graph(graph, stream, 1, invoke);
  const auto replay = [&](const Values &ids, const Values &map, const Values &sorted) {
    moved.ids.reset(ids);
    moved.map.reset(map);
    checked(cudaGraphLaunch(graph.executable, stream));
    checked(cudaStreamSynchronize(stream));
    require(moved.sorted.read() == sorted && moved.experts.read() == Values{0, 1, -1, -1, 94} &&
                moved.count.read() == Values{4, 95},
            "MoE alignment graph changed group order, padding, or guards");
    require(moved.ids.read() == ids && moved.map.read() == map,
            "MoE alignment graph modified a read-only operand");
  };
  replay(moved.ids.initial, moved.map.initial, {2, 3, 1, 5, 6, 6, 6, 6, 93});
  replay({1, 3, 0, 3, 2, -1, 91}, {0, 1, 0, -1, 92}, {2, 4, 0, 6, 6, 6, 6, 6, 93});
}

void verify_rebind(const Context &original, const Context &rebound) {
  Bindings first(original.device), moved(rebound.device);
  const Contract::Attrs attrs{2, 2};
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Contract>(original, first.args, attrs);
  require(plan.capture_safe() && !plan.workspace_size_in_bytes(),
          "typed MoE alignment changed capture or workspace policy");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_live_graph(stream, moved, [&] { plan.run(rebound, moved.args); });
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = MoeAlignBlockSize::DefaultConfig(original.device.type());
  Config slot;
  slot.set_implementation_index(0);
  const auto &a = first.args;
  const auto &b = moved.args;
  require(MoeAlignBlockSize::CanMake(config, a.topk_ids, a.expert_map, 2, 2,
                                    a.sorted_token_ids, a.experts_ids, a.num_tokens_post_pad) &&
              MoeAlignBlockSize::CanMake(slot, a.topk_ids, a.expert_map, 2, 2,
                                        a.sorted_token_ids, a.experts_ids, a.num_tokens_post_pad),
          "legacy MoE alignment changed default or slot-zero support");
  auto legacy = MoeAlignBlockSize::Make(slot, a.topk_ids, a.expert_map, 2, 2,
                                        a.sorted_token_ids, a.experts_ids, a.num_tokens_post_pad);
  require(legacy->capture_safe() && !legacy->workspace_size_in_bytes(),
          "legacy MoE alignment changed capture or workspace policy");
  Handle handle;
  handle.set_stream(rebound.stream);
  verify_live_graph(stream, moved, [&] {
    (*legacy)(handle, b.topk_ids, b.expert_map, 2, 2, b.sorted_token_ids,
              b.experts_ids, b.num_tokens_post_pad);
  });
  const auto expected = moved.sorted.read();
  MoeAlignBlockSize::Call(handle, config, b.topk_ids, b.expert_map, 2, 2,
                          b.sorted_token_ids, b.experts_ids, b.num_tokens_post_pad);
  checked(cudaStreamSynchronize(stream));
  require(moved.sorted.read() == expected, "legacy MoE alignment Call changed sorted indices");
#endif
  require(first.sorted.read() == first.sorted.initial &&
              first.experts.read() == first.experts.initial && first.count.read() == first.count.initial,
          "MoE alignment graph wrote to its original binding");
  for (const auto *buffer : {&moved.sorted, &moved.experts, &moved.count}) {
    std::cout << "BITS";
    for (auto value : buffer->read())
      std::cout << ' ' << value;
    std::cout << '\n';
  }
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.moe_align_block_size.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.moe_align_block_size";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA MoE alignment provider");
#include "cases.inc"
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    verify_rebind(original, rebound);
    std::cout << "NVIDIA_MOE_ALIGN_BLOCK_SIZE_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
