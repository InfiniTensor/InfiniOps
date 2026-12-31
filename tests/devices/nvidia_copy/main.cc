#include <infini/ops/build_config.h>
#include <infini/ops/contracts/copy.h>
#include <infini/ops/testing/unary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cuda.h>
#include <cstdint>
#include <iostream>
#include <string_view>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Copy;

void run_case(const Context &context, const Context &rebound,
              const testing::UnaryCase &fixture, bool non_blocking) {
  const auto stream = static_cast<cudaStream_t>(context.stream);
  const auto replay_stream = static_cast<cudaStream_t>(rebound.stream);
  const auto initial = fixture.initial.empty() ? std::vector<float>{-37} : fixture.initial;
  const auto expected = fixture.expected.empty() ? initial : fixture.expected;
  Buffer input(fixture.input), input_new(fixture.input), output(initial), output_new(initial);
  const auto make_view = [&](const Buffer &data, const Tensor::Shape &shape, const Tensor::Strides &strides) {
    return Tensor(data.data.get(), shape, DataType::kFloat32, context.device,
                  testing::suite_strides(shape, strides));
  };
  const auto x = make_view(input, fixture.input_shape, fixture.input_strides);
  const auto y = make_view(output, fixture.output_shape, fixture.output_strides);
  const auto x_rebound = make_view(input_new, fixture.input_shape, fixture.input_strides);
  const auto y_rebound = make_view(output_new, fixture.output_shape, fixture.output_strides);
  auto plan = functional::prepare_copy(context, x, y, {non_blocking});
  require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "Copy plan capability changed");
  plan.run(rebound, {x_rebound, y_rebound});
  checked(cudaStreamSynchronize(replay_stream));
  require(output_new.read() == expected, "first rebound Copy differs from shared golden");
  plan.run(context, {x, y});
  checked(cudaStreamSynchronize(stream));
  require(output.read() == expected, "Copy differs from shared golden");
  if (y_rebound.numel()) {
    const auto node = !INFINIOPS_ENABLE_LM_COMPAT && x.numel() == y.numel() &&
                              x.IsContiguous() && y.IsContiguous()
                          ? cudaGraphNodeTypeMemcpy : cudaGraphNodeTypeKernel;
    verify_single_kernel_graph(replay_stream, output_new, initial, expected,
                               [&] { plan.run(rebound, {x_rebound, y_rebound}); }, node);
  }
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Copy::DefaultConfig(context.device.type());
  require(config.implementation_index() == 0 && Copy::CanMake(config, x, non_blocking, y),
          "legacy NVIDIA Copy slot or support changed");
  Handle handle;
  handle.set_stream(context.stream);
  output.reset(initial);
  Copy::Call(handle, config, x, non_blocking, y);
  checked(cudaStreamSynchronize(stream));
  require(output.read() == expected, "legacy Copy Call differs");
  auto instance = Copy::Make(config, x, non_blocking, y);
  require(instance->capture_safe() && instance->workspace_size_in_bytes() == 0,
          "legacy Copy plan capability changed");
  handle.set_stream(rebound.stream);
  if (y_rebound.numel())
    verify_single_kernel_graph(replay_stream, output_new, initial, expected, [&] {
      (*instance)(handle, x_rebound, non_blocking, y_rebound);
    });
#endif
  require(input.read() == fixture.input && input_new.read() == fixture.input,
          "Copy changed read-only input");
  std::cout << "BITS";
  for (float value : output.read()) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    std::cout << ' ' << std::hex << bits;
  }
  std::cout << std::dec << '\n';
}

void check_context(const Context &context) {
  Buffer input({1, 2}), output({0, 0, 0, 0});
  Tensor x(input.data.get(), {1, 2}, DataType::kFloat32, context.device);
  Tensor y(output.data.get(), {2, 2}, DataType::kFloat32, context.device);
  auto plan = functional::prepare_copy(context, x, y, {});
  auto rejects = [&](const Context &other) {
    try {
      plan.run(other, {x, y});
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  CUcontext primary{}, second{};
  require(cuCtxGetCurrent(&primary) == CUDA_SUCCESS && primary &&
          cuCtxCreate(&second, 0, 0) == CUDA_SUCCESS, "cannot create secondary context");
  CUstream foreign{};
  require(cuStreamCreate(&foreign, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS, "foreign stream");
  Context other{context.device};
  other.stream = foreign;
  const bool wrong_context = rejects(other);
  require(cuCtxSetCurrent(primary) == CUDA_SUCCESS, "restore primary");
  const bool wrong_stream = rejects(other);
  const bool selectable = bool(sdk::global_registry().can_prepare<Contract>(other, {x, y}, {}));
  require(cuCtxDestroy(second) == CUDA_SUCCESS, "destroy secondary context");
  require(wrong_context && wrong_stream && !selectable, "Copy accepted a foreign stream or context");
  plan.run(context, {x, y});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream)));
  require(output.read() == std::vector<float>({1, 2, 1, 2}), "rejected rebind damaged the original plan");
}

void check_alias(const Context &context) {
  const auto stream = static_cast<cudaStream_t>(context.stream);
  Buffer data({1, 2, 3});
  Tensor view(data.data.get(), {2}, DataType::kFloat32, context.device);
  auto plan = functional::prepare_copy(context, view, view, {});
  Graph graph;
  checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  plan.run(context, {view, view});
  checked(cudaStreamEndCapture(stream, &graph.graph));
  std::size_t nodes = 0;
  checked(cudaGraphGetNodes(graph.graph, nullptr, &nodes));
  require(nodes == 0 && data.read() == std::vector<float>({1, 2, 3}),
          "an identical Copy view must submit no kernel");
  auto *offset = static_cast<float *>(data.data.get()) + 1;
  const Tensor partial(offset, {2}, DataType::kFloat32, context.device);
  require(!sdk::global_registry().can_prepare<Contract>(context, {view, partial}, {}),
          "Copy accepted overlap between distinct views");
}
} // namespace

int main(int argc, char **argv) {
  try {
    constexpr auto device = Device::Type::kNvidia;
    const auto ids = sdk::global_registry().provider_ids<Contract>(device);
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.copy.0:") + Contract::hash;
    require(Copy::active_implementation_indices(device) == std::vector<std::size_t>{0},
            "legacy NVIDIA Copy slot list changed");
#else
    const std::string id = "nvidia.cuda.copy";
#endif
    require(ids == std::vector<std::string>{id}, "wrong NVIDIA Copy provider ID");
    std::cout << "PROVIDER " << id << '\n';
    if (argc == 2 && std::string_view(argv[1]) == "--registry")
      return 0;
    require(argc == 2 && std::string_view(argv[1]) == "--device", "select --registry or --device");
    checked(cudaSetDevice(0));
    Context context{Device(device, 0)}, rebound{context.device};
    Stream first, second;
    context.stream = first.handle;
    rebound.stream = second.handle;
#include "cases.inc"
#if !INFINIOPS_ENABLE_LM_COMPAT && __has_include(<infini/rt/copy_layout.h>)
    // Padded rows must replay as one DMA node without retaining input padding.
    constexpr std::size_t rows = 8192, width = 512;
    std::vector<float> padded(rows * (width + 1), -1), expected(rows * width);
    for (std::size_t i = 0; i < expected.size(); ++i)
      padded[i + i / width] = expected[i] = static_cast<float>(i);
    const std::vector<float> initial(expected.size(), -2);
    Buffer src(padded), dst(initial);
    Tensor x(src.data.get(), {rows, width}, DataType::kFloat32, context.device, {width + 1, 1});
    Tensor y(dst.data.get(), {rows, width}, DataType::kFloat32, context.device);
    auto gather = functional::prepare_copy(context, x, y, {});
    verify_single_kernel_graph(first.handle, dst, initial, expected,
                               [&] { gather.run(context, {x, y}); }, cudaGraphNodeTypeMemcpy);
#endif
    check_alias(context);
    check_context(context);
    std::cout << "NVIDIA_COPY_DEVICE_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
