#include "rms_norm_suite.h"
#include <cuda_runtime.h>
#include <infini/ops.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing;

void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

struct Stream {
  cudaStream_t value{};
  Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(value); }
};

struct Graph {
  cudaGraph_t value{};
  cudaGraphExec_t executable{};
  ~Graph() {
    if (executable)
      cudaGraphExecDestroy(executable);
    if (value)
      cudaGraphDestroy(value);
  }
};

struct Buffer {
  float *address{};
  const std::size_t count;
  explicit Buffer(const std::vector<float> &values) : count(values.size()) {
    check(cudaMalloc(reinterpret_cast<void **>(&address), count * sizeof(float)));
    try {
      put(values);
    } catch (...) {
      cudaFree(address);
      throw;
    }
  }
  ~Buffer() { cudaFree(address); }
  Buffer(const Buffer &) = delete;

  void put(const std::vector<float> &values) const {
    rms_require(values.size() == count, "input size mismatch");
    check(cudaMemcpy(address, values.data(), count * sizeof(float),
                     cudaMemcpyHostToDevice));
  }
  std::vector<float> get() const {
    std::vector<float> values(count);
    check(cudaMemcpy(values.data(), address, count * sizeof(float),
                     cudaMemcpyDeviceToHost));
    return values;
  }
};

void record(const std::string &path, const std::vector<float> &values) {
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char *>(values.data()),
             values.size() * sizeof(float));
  rms_require(bool(file), "failed to write " + path);
}

// DTK may represent several submissions with fewer graph nodes.
// The replay checks below verify the output of each operator.
void verify_graph(cudaGraph_t graph) {
  std::size_t nodes = 0, edges = 0;
  check(cudaGraphGetNodes(graph, nullptr, &nodes));
  check(cudaGraphGetEdges(graph, nullptr, nullptr, &edges));
  rms_require(nodes >= 2 && edges >= 1, "missing mixed Graph dependency");
  std::vector<cudaGraphNode_t> from(edges), to(edges);
  check(cudaGraphGetEdges(graph, from.data(), to.data(), &edges));
  bool ordered_dependency = false;
  for (std::size_t i = 0; i < edges; ++i)
    ordered_dependency |= from[i] && to[i] && from[i] != to[i];
  rms_require(ordered_dependency, "Graph requires an edge between distinct nodes");
  std::cout << "GRAPH nodes=" << nodes << " edges=" << edges << '\n';
}

void run_graph(const Device &device, const std::string &out_dir) {
  const std::vector<float> first{1, 2, 3, 4}, second{2, -1, -3, 1};
  const std::vector<float> matrix{5, 6, 7, 8}, weights{1, .5f};
  const std::vector<float> bias{.25f, -.5f, .25f, -.5f}, initial(4, -99.f);
  constexpr float eps = .25f, prepared_eps = 4.f;
  Stream stream;
  Buffer input(first), rhs(matrix), weight(weights), offset(bias);
  Buffer product(initial), normalized(initial), output(initial);
  auto tensor = [&](Buffer &buffer, Tensor::Shape shape) {
    return Tensor(buffer.address, std::move(shape), DataType::kFloat32, device);
  };
  auto a = tensor(input, {2, 2}), b = tensor(rhs, {2, 2}),
       c = tensor(product, {2, 2}), w = tensor(weight, {2}),
       y = tensor(normalized, {2, 2}), d = tensor(offset, {2, 2}),
       z = tensor(output, {2, 2});
  Config slot_zero;
  slot_zero.set_implementation_index(0);
  auto gemm = Gemm::Make(slot_zero, a, b, c);
  auto rms = RmsNorm::Make(slot_zero, c, w, prepared_eps, y);
  auto add = Add::Make(slot_zero, y, d, 1., z);
  rms_require(gemm && rms && add, "SDK did not prepare all three slot 0 operators");
  const auto fixed_policy = [&] {
    rms_require(!gemm->capture_safe() && !rms->capture_safe() &&
                    !add->capture_safe(),
                "legacy capture declaration changed");
  };
  fixed_policy();
  gemm->set_stream(stream.value);
  rms->set_stream(stream.value);
  add->set_stream(stream.value);
  const auto execute = [&] {
    (*gemm)(a, b, c);
    (*rms)(c, w, eps, y);
    (*add)(y, d, 1., z);
  };
  execute();
  check(cudaStreamSynchronize(stream.value));
  {
    // Rebind both operands and the stream without preparing a new RMSNorm.
    Stream rebound_stream;
    Buffer rebound_out(initial);
    auto rebound = tensor(rebound_out, {2, 2});
    const RmsNormLayout layout{{2, 2}, {2, 1}};
    rms->set_stream(rebound_stream.value);
    const auto verify = [&](float expected_eps) {
      check(cudaStreamSynchronize(rebound_stream.value));
      rms_check_output(rebound_out.get(),
                       rms_reference(first, weights, initial, layout, layout, expected_eps),
                       layout, "rebound RMSNorm epsilon");
      rebound_out.put(initial);
    };
    (*rms)(a, w, rebound);
    verify(prepared_eps);
    (*rms)(a, w, eps, rebound);
    verify(eps);
    (*rms)(a, w, rebound);
    verify(prepared_eps);
    rms->set_stream(stream.value);
  }
  product.put(initial);
  normalized.put(initial);
  output.put(initial);
  Graph graph;
  check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeRelaxed));
  try {
    execute();
  } catch (...) {
    cudaStreamEndCapture(stream.value, &graph.value);
    throw;
  }
  check(cudaStreamEndCapture(stream.value, &graph.value));
  rms_exact(product.get(), initial, "capture wrote GEMM output");
  rms_exact(normalized.get(), initial, "capture wrote RMSNorm output");
  rms_exact(output.get(), initial, "capture wrote Add output");
  verify_graph(graph.value);
  check(cudaGraphInstantiate(&graph.executable, graph.value, nullptr, nullptr, 0));

  const RmsNormLayout layout{{2, 2}, {2, 1}};
  const std::vector<float> products[] = {{19, 22, 43, 50}, {3, 4, -8, -10}};
  for (int replay = 0; replay < 2; ++replay) {
    input.put(replay == 0 ? first : second);
    product.put(initial);
    normalized.put(initial);
    output.put(initial);
    check(cudaGraphLaunch(graph.executable, stream.value));
    check(cudaStreamSynchronize(stream.value));
    const auto expected_rms =
        rms_reference(products[replay], weights, initial, layout, layout, eps);
    auto expected_add = expected_rms;
    for (std::size_t i = 0; i < expected_add.size(); ++i)
      expected_add[i] += bias[i];
    const std::string suffix = "-" + std::to_string(replay) + ".bin";
    const auto actual_gemm = product.get();
    const auto actual_rms = normalized.get();
    const auto actual_add = output.get();
    rms_exact(actual_gemm, products[replay], "replayed GEMM");
    rms_check_output(actual_rms, expected_rms, layout, "replayed RMSNorm");
    rms_check_output(actual_add, expected_add, layout, "replayed Add");
    record(out_dir + "/gemm" + suffix, actual_gemm);
    record(out_dir + "/rms" + suffix, actual_rms);
    record(out_dir + "/add" + suffix, actual_add);
  }
  fixed_policy();
  std::cout << "PASS mixed Graph replays=2 legacy_capture_safe=false\n";
}

void verify_fused_rms_rebind(const Device &device, const std::string &out_dir) {
  constexpr float prepared_epsilon = 4.f, invocation_epsilon = 121.f;
  const RmsNormLayout input_layout{{2, 2}, {3, 1}};
  const RmsNormLayout residual_layout{{2, 2}, {4, 1}};
  const std::vector<float> input_first{1, -2, 91, 2, 0, 92};
  const std::vector<float> residual_first{2, 1, 81, 82, -1, 3, 83, 84};
  const std::vector<float> input_second{-3, 0, 71, 0, -1, 72};
  const std::vector<float> residual_second{2, 3, 61, 62, 3, 0, 63, 64};
  const std::vector<float> weights{2, 3};

  Stream first_stream, second_stream;
  Buffer input(input_first), residual(residual_first), moved_input(input_second),
      moved_residual(residual_second), weight(weights);
  auto view = [&](Buffer &buffer, const RmsNormLayout &layout) {
    return Tensor(buffer.address, layout.shape, DataType::kFloat32, device, layout.strides);
  };
  Tensor a = view(input, input_layout), b = view(residual, residual_layout),
         a_next = view(moved_input, input_layout), b_next = view(moved_residual, residual_layout);
  const std::optional<Tensor> w{Tensor(weight.address, {2}, DataType::kFloat32, device)};
  Config config;
  config.set_implementation_index(0);
  rms_require(FusedAddRmsNorm::CanMake(config, a, b, w, prepared_epsilon),
              "legacy fused RMS slot 0 is unavailable");
  auto op = FusedAddRmsNorm::Make(config, a, b, w, prepared_epsilon);
  rms_require(op && !op->capture_safe() && op->workspace_size_in_bytes() == 0,
              "legacy fused RMS capture or workspace changed");

  op->set_stream(first_stream.value);
  (*op)(a, b, w, invocation_epsilon);
  check(cudaStreamSynchronize(first_stream.value));
  const auto first_output = input.get(), first_sum = residual.get();
  const std::vector<float> packed_first{3, -1, 1, 3};
  const RmsNormLayout packed{{2, 2}, {2, 1}};
  rms_check_output(first_output, rms_reference(packed_first, weights, input_first, packed,
                                               input_layout, prepared_epsilon),
                   input_layout, "prepared fused RMS epsilon and explicit weight");
  rms_exact(first_sum, {3, -1, 81, 82, 1, 3, 83, 84}, "first fused residual and guards");

  op->set_stream(second_stream.value);
  (*op)(a_next, b_next, std::nullopt, invocation_epsilon);
  check(cudaStreamSynchronize(second_stream.value));
  const auto second_output = moved_input.get(), second_sum = moved_residual.get();
  const std::vector<float> packed_second{-1, 3, 3, -1}, unit_weights{1, 1};
  rms_check_output(second_output, rms_reference(packed_second, unit_weights, input_second,
                                                packed, input_layout, prepared_epsilon),
                   input_layout, "rebound fused RMS with absent weight");
  rms_exact(second_sum, {-1, 3, 61, 62, 3, -1, 63, 64}, "rebound fused residual and guards");
  rms_exact(input.get(), first_output, "rebound fused RMS reused old input storage");
  rms_exact(residual.get(), first_sum, "rebound fused RMS reused old residual storage");
  rms_exact(weight.get(), weights, "fused RMS changed weight storage");

  record(out_dir + "/fused-input-0.bin", first_output);
  record(out_dir + "/fused-residual-0.bin", first_sum);
  record(out_dir + "/fused-input-1.bin", second_output);
  record(out_dir + "/fused-residual-1.bin", second_sum);
  std::cout << "PASS legacy fused RMS prepared epsilon and live bindings\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    const bool fused_rms = argc == 5 && std::string(argv[4]) == "--fused-rms-rebind";
    rms_require(argc == 4 || fused_rms,
                "usage: hygon_mixed_graph ORDINAL PCI_BDF EXISTING_OUT [--fused-rms-rebind]");
    std::size_t end = 0;
    const int ordinal = std::stoi(argv[1], &end);
    rms_require(ordinal >= 0 && argv[1][end] == '\0', "invalid device ordinal");
    char bdf[32]{};
    check(cudaDeviceGetPCIBusId(bdf, sizeof(bdf), ordinal));
    rms_require(std::string(bdf) == argv[2], "physical DCU differs from admitted PCI BDF");
    check(cudaSetDevice(ordinal));
    std::cout << "DEVICE ordinal=" << ordinal << " pci=" << bdf << '\n';
    const Device device(Device::Type::kHygon, ordinal);
    run_graph(device, argv[3]);
    if (fused_rms)
      verify_fused_rms_rebind(device, argv[3]);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
