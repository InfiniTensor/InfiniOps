#include <infini/ops/build_config.h>
#include <infini/ops/contracts/gemm.h>
#include <infini/ops/testing/binary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <cstdint>
#include <iostream>
#include <string_view>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Contract = contracts::Gemm;

template <class T>
void check_graph(cudaStream_t stream, Buffer &out, const std::vector<float> &initial,
                 const std::vector<float> &expected, T execute) {
  Graph graph;
  checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  try {
    execute();
  } catch (...) {
    cudaStreamEndCapture(stream, &graph.graph);
    throw;
  }
  checked(cudaStreamEndCapture(stream, &graph.graph));
  std::size_t count = 0;
  checked(cudaGraphGetNodes(graph.graph, nullptr, &count));
  require(count != 0, "cuBLAS submitted an empty Graph");
  checked(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
  for (int replay = 0; replay < 2; ++replay) {
    out.reset(initial);
    checked(cudaGraphLaunch(graph.executable, stream));
    checked(cudaStreamSynchronize(stream));
    const auto values = out.read();
    require(std::memcmp(expected.data(), values.data(), out.bytes()) == 0,
            "cuBLAS Graph replay differs from eager execution");
  }
}

void run_case(const Context &context, const testing::BinaryCase &fixture, Contract::Attrs attrs) {
  auto stream = static_cast<cudaStream_t>(context.stream);
  Buffer a_data(fixture.input), b_data(fixture.other), y_data(fixture.initial), z_data(fixture.initial);
  const auto make_view = [&](const Buffer &data, const Tensor::Shape &shape, const Tensor::Strides &strides) {
    return Tensor(data.data.get(), shape, DataType::kFloat32, context.device,
                  testing::suite_strides(shape, strides));
  };
  const auto a = make_view(a_data, fixture.input_shape, fixture.input_strides);
  const auto b = make_view(b_data, fixture.other_shape, fixture.other_strides);
  const auto y = make_view(y_data, fixture.output_shape, fixture.output_strides);
  const auto z = make_view(z_data, fixture.output_shape, fixture.output_strides);
  for (const bool full_fp32 : {false, true}) {
    attrs.full_fp32 = full_fp32;
    auto plan = functional::prepare_gemm(context, a, b, y, attrs);
    require(plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
            "GEMM plan capability changed");
    y_data.reset(fixture.initial);
    plan.run(context, {a, b, y});
    checked(cudaStreamSynchronize(stream));
    const auto values = y_data.read();
    require(values == fixture.expected, "GEMM differs from the shared golden");
    check_graph(stream, z_data, fixture.initial, values, [&] { plan.run(context, {a, b, z}); });
#if INFINIOPS_ENABLE_LM_COMPAT
    using Precision = GemmConfig::Fp32Precision;
    GemmConfig config(full_fp32 ? Precision::FullFp32 : Precision::DefaultFast);
    config.set_implementation_index(0);
    const std::optional<Tensor> no_addend;
    Handle handle;
    handle.set_stream(context.stream);
    require(Gemm::CanMake(config, a, b, no_addend, attrs.alpha, 0.f, attrs.trans_a, attrs.trans_b, y),
            "legacy GEMM slot 0 no longer accepts the fixture");
    auto legacy = Gemm::Make(config, a, b, no_addend, attrs.alpha, 0.f, attrs.trans_a, attrs.trans_b, y);
    require(legacy->capture_safe() && legacy->workspace_size_in_bytes() == 0,
            "legacy GEMM plan capability changed");
    check_graph(stream, z_data, fixture.initial, values, [&] {
      (*legacy)(handle, a, b, no_addend, attrs.alpha, 0.f, attrs.trans_a, attrs.trans_b, z);
    });
    y_data.reset(fixture.initial);
    Gemm::Call(handle, config, a, b, no_addend, attrs.alpha, 0.f, attrs.trans_a, attrs.trans_b, y);
    checked(cudaStreamSynchronize(stream));
    require(y_data.read() == values, "legacy GEMM Call differs from the prepared result");
#endif
    require(a_data.read() == fixture.input && b_data.read() == fixture.other, "GEMM wrote to an operand");
    std::cout << "BITS";
    for (float value : values) {
      std::uint32_t bits;
      std::memcpy(&bits, &value, sizeof(bits));
      std::cout << ' ' << std::hex << bits;
    }
    std::cout << std::dec << '\n';
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    constexpr auto device = Device::Type::kNvidia;
    const auto ids = sdk::global_registry().provider_ids<Contract>(device);
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.gemm.0:") + Contract::hash;
    require(Gemm::active_implementation_indices(device) == std::vector<std::size_t>{0},
            "legacy NVIDIA GEMM slots changed");
#else
    const std::string id = "nvidia.cublas.gemm";
#endif
    require(ids == std::vector<std::string>{id}, "wrong NVIDIA GEMM provider ID");
    std::cout << "PROVIDER " << id << '\n';
    if (argc == 2 && std::string_view(argv[1]) == "--registry")
      return 0;
    require(argc == 2 && std::string_view(argv[1]) == "--device", "select --registry or --device");
    checked(cudaSetDevice(0));
    Context context{Device(device, 0)};
    Stream stream;
    context.stream = stream.handle;
#include "cases.inc"
    std::cout << "NVIDIA_GEMM_DEVICE_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
