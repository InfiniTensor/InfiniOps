#include <infini/ops/build_config.h>
#include <infini/ops/contracts/argmax.h>
#include <infini/ops/testing/nvidia_unary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using testing::nvidia_suite::buffer;
using testing::nvidia_suite::download;
using Contract = contracts::Argmax;

template <class Invoke>
void verify_wide_graph(cudaStream_t stream, void *output, Invoke invoke) {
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
  require(count == 2, "wide Argmax must capture both reduction stages");
  std::array<cudaGraphNode_t, 2> nodes{};
  checked(cudaGraphGetNodes(graph.graph, nodes.data(), &count));
  for (auto node : nodes) {
    cudaGraphNodeType type{};
    checked(cudaGraphNodeGetType(node, &type));
    require(type == cudaGraphNodeTypeKernel, "Argmax graph stage is not a kernel");
  }
  checked(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
  const std::vector<std::int64_t> initial(4, -99), golden{-99, 2047, 17, -99};
  std::vector<std::int64_t> result(4);
  for (int replay = 0; replay < 2; ++replay) {
    checked(cudaMemcpy(output, initial.data(), initial.size() * sizeof(std::int64_t),
                       cudaMemcpyHostToDevice));
    checked(cudaGraphLaunch(graph.executable, stream));
    checked(cudaStreamSynchronize(stream));
    download(output, result);
    require(result == golden, "Argmax Graph changed first-index or NaN semantics");
  }
}

template <class Invoke>
void require_rejection(Invoke invoke) {
  try {
    invoke();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("wide Argmax accepted invalid workspace");
}

void verify_wide_protocol(const Context &context, Context rebound) {
  constexpr std::size_t width = 2053;
  std::vector<float> values(2 * width, -1.F);
  values[2047] = values[2050] = 5.F;
  values[width + 17] = values[width + 2051] = std::numeric_limits<float>::quiet_NaN();
  const std::vector<std::int64_t> initial(4, -99);
  auto original = buffer(values), moved = buffer(values);
  auto output = buffer(initial), output_moved = buffer(initial);
  auto scratch = buffer(std::vector<std::uint64_t>(4));
  const Tensor x(original.get(), {2, width}, DataType::kFloat32, context.device);
  const Tensor u(moved.get(), {2, width}, DataType::kFloat32, context.device);
  const Tensor y(static_cast<std::int64_t *>(output.get()) + 1, {2}, DataType::kInt64, context.device);
  const Tensor v(static_cast<std::int64_t *>(output_moved.get()) + 1, {2}, DataType::kInt64, context.device);
  const Contract::Attrs attrs{std::int64_t{1}, false};
  auto plan = functional::prepare_argmax(context, x, y, attrs);
  const auto bytes = plan.workspace_size_in_bytes();
  require(bytes == 32 && plan.capture_safe(), "wide Argmax workspace or capture policy changed");
  require_rejection([&] { plan.run(rebound, {u, v}); });
  rebound.workspace = scratch.get();
  rebound.workspace_size_in_bytes = bytes - 1;
  require_rejection([&] { plan.run(rebound, {u, v}); });
  rebound.workspace = moved.get();
  rebound.workspace_size_in_bytes = bytes;
  require_rejection([&] { plan.run(rebound, {u, v}); });
  std::vector<std::int64_t> observed(initial.size());
  download(output_moved.get(), observed);
  require(observed == initial, "Argmax wrote output after workspace rejection");
  rebound.workspace = scratch.get();
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  verify_wide_graph(stream, output_moved.get(), [&] { plan.run(rebound, {u, v}); });
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Argmax::DefaultConfig(context.device.type());
  require(Argmax::active_implementation_indices(context.device.type()) == std::vector<std::size_t>{0} &&
              Argmax::CanMake(config, x, attrs.dim, attrs.keepdim, y),
          "legacy Argmax slot or support changed");
  auto legacy = Argmax::Make(config, x, attrs.dim, attrs.keepdim, y);
  require(legacy->workspace_size_in_bytes() == bytes && legacy->capture_safe(),
          "legacy Argmax wide Graph policy changed");
  Handle handle;
  handle.set_stream(rebound.stream);
  handle.set_workspace(rebound.workspace);
  handle.set_workspace_size_in_bytes(bytes);
  verify_wide_graph(stream, output_moved.get(),
                    [&] { (*legacy)(handle, u, attrs.dim, attrs.keepdim, v); });
#endif
  download(output.get(), observed);
  require(observed == initial, "Argmax wrote the address used only during preparation");
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.argmax.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.argmax";
#endif
    require(registry.provider_ids<Contract>(device) == std::vector<std::string>{id},
            "wrong NVIDIA Argmax provider ID");
#include "cases.inc"
    Stream first, second;
    Context context(Device(device, 0)), rebound(Device(device, 0));
    context.stream = first.handle;
    rebound.stream = second.handle;
    verify_wide_protocol(context, rebound);
    std::cout << "NVIDIA_ARGMAX_SHARED_AND_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
