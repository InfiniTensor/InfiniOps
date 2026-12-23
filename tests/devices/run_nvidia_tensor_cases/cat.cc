#include <infini/ops/build_config.h>
#include <infini/ops/contracts/cat.h>
#include <infini/ops/contracts/copy.h>
#include <infini/ops/testing/tensor_cases.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Cat;

void report_bits(const std::vector<float> &values) {
  std::cout << "BITS";
  for (auto value : values) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}

void verify_fast_without_copy(const Context &context) {
  const auto &registry = sdk::global_registry();
  require(registry.provider_ids<contracts::Copy>(context.device.type()).empty(),
          "Cat-only installation unexpectedly contains Copy");
  const std::vector<float> initial(4, -37.F);
  Buffer x({1, 2}), y({3, 4}), out(initial);
  const auto device = context.device;
  const Tensor first(x.data.get(), {1, 2}, DataType::kFloat32, device);
  const Tensor second(y.data.get(), {1, 2}, DataType::kFloat32, device);
  const Tensor result(out.data.get(), {2, 2}, DataType::kFloat32, device);
  const Tensor column_a(x.data.get(), {2, 1}, DataType::kFloat32, device);
  const Tensor column_b(y.data.get(), {2, 1}, DataType::kFloat32, device);
  require(!registry.can_prepare<Contract>(context, {{column_a, column_b}, result}, {-1}) &&
              out.read() == initial,
          "Cat accepted a composed layout with no Copy provider");
  const auto stream = static_cast<cudaStream_t>(context.stream);
  auto plan = functional::prepare_cat(context, {first, second}, result, {0});
  require(plan.capture_safe() && !plan.workspace_size_in_bytes(), "Cat fast route lost graph eligibility");
  verify_single_kernel_graph(stream, out, initial, {1, 2, 3, 4},
                             [&] { plan.run(context, {{first, second}, result}); });
  std::cout << "NVIDIA_CAT_WITHOUT_COPY_PASS\n";
}

void verify_mixed_graph(const Context &original, const Context &rebound) {
  const std::vector<float> initial(4, -37.F), expected{1, 3, 2, 4};
  Buffer x({1, 2}), y({3, 4}), intermediate(initial), final(initial);
  Buffer x2({1, 2}), y2({3, 4}), intermediate2(initial), final2(initial);
  const auto view = [&](const Buffer &buffer, Tensor::Shape shape) {
    return Tensor(buffer.data.get(), shape, DataType::kFloat32, original.device);
  };
  const auto left = view(x, {2, 1}), right = view(y, {2, 1});
  const auto mid = view(intermediate, {2, 2}), out = view(final, {2, 2});
  const auto left2 = view(x2, {2, 1}), right2 = view(y2, {2, 1});
  const auto mid2 = view(intermediate2, {2, 2}), out2 = view(final2, {2, 2});
  auto cat = functional::prepare_cat(original, {left, right}, mid, {-1});
  auto copy = functional::prepare_copy(original, mid, out, {false});
  require(cat.capture_safe() && copy.capture_safe() &&
              !cat.workspace_size_in_bytes() && !copy.workspace_size_in_bytes(),
          "prepared Cat or Copy lost graph eligibility");
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  Graph graph;
  checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  try {
    cat.run(rebound, {{left2, right2}, mid2});
    copy.run(rebound, {mid2, out2});
  } catch (...) {
    cudaStreamEndCapture(stream, &graph.graph);
    throw;
  }
  checked(cudaStreamEndCapture(stream, &graph.graph));
  std::size_t nodes = 0;
  checked(cudaGraphGetNodes(graph.graph, nullptr, &nodes));
  require(nodes == 3, "expected two prepared Copy child submissions and the explicit Copy");
  checked(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
  for (int replay = 0; replay < 2; ++replay) {
    intermediate2.reset(initial);
    final2.reset(initial);
    checked(cudaGraphLaunch(graph.executable, stream));
    checked(cudaStreamSynchronize(stream));
    require(intermediate2.read() == expected && final2.read() == expected,
            "Cat and Copy mixed graph replay changed an output");
  }
  report_bits(final2.read());
#if INFINIOPS_ENABLE_LM_COMPAT
  struct TrackingHandle final : Handle {
    int &calls;
    int &fail_at;
    TrackingHandle(int &calls, int &fail_at) : calls(calls), fail_at(fail_at) {}
    std::unique_ptr<Handle> Clone() const override {
      if (++calls == fail_at)
        throw std::runtime_error("Cat child Clone sentinel");
      return std::make_unique<TrackingHandle>(*this);
    }
  };
  int calls = 0, fail_at = 2;
  TrackingHandle handle(calls, fail_at);
  handle.set_stream(rebound.stream);
  const auto config = Cat::DefaultConfig(original.device.type());
  const std::vector<Tensor> inputs{left, right};
  auto legacy = Cat::Make(config, inputs, -1, mid);
  intermediate.reset(initial);
  bool rejected = false;
  try {
    (*legacy)(handle, inputs, -1, mid);
  } catch (const std::runtime_error &error) {
    rejected = std::string_view(error.what()) == "Cat child Clone sentinel";
  }
  require(rejected && intermediate.read() == initial, "first child Clone failure wrote output");
  calls = 0;
  fail_at = 0;
  (*legacy)(handle, inputs, -1, mid);
  checked(cudaStreamSynchronize(stream));
  require(calls == 3 && intermediate.read() == expected, "legacy Cat changed Clone order or result");
#endif
}
} // namespace

int main(int argc, char **argv) {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.cat.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.cat";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "unexpected NVIDIA Cat provider");
    Stream first, second;
    Context original(Device(device, 0)), rebound(Device(device, 0));
    original.stream = first.handle;
    rebound.stream = second.handle;
    if (argc == 2 && std::string_view(argv[1]) == "--fast-only") {
      verify_fast_without_copy(original);
      return 0;
    }
#include "cases.inc"
    verify_mixed_graph(original, rebound);
    std::cout << "NVIDIA_CAT_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
