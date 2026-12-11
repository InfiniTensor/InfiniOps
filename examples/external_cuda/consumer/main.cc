#include "cases.h"
#include <cuda_runtime_api.h>
#include <infini/ops/contracts/rms_norm.h>
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_assembled_providers(Registry &);
}
namespace {
using namespace infini::ops;
using namespace infini::ops::testing;
using Contract = contracts::RmsNorm;
constexpr char kExternalProvider[] = EXTERNAL_RMS_PROVIDER_ID;
void cuda(cudaError_t value) {
  if (value != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(value));
}
struct Buffer {
  float *data = nullptr;
  std::size_t size;
  explicit Buffer(std::size_t size) : size(size) {
    cuda(cudaMalloc(&data, size * sizeof(float)));
  }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer &) = delete;
  void put(const std::vector<float> &v) {
    rms_require(v.size() == size, "upload size");
    cuda(cudaMemcpy(data, v.data(), size * sizeof(float),
                    cudaMemcpyHostToDevice));
  }
  std::vector<float> get() const {
    std::vector<float> v(size);
    cuda(cudaMemcpy(v.data(), data, size * sizeof(float),
                    cudaMemcpyDeviceToHost));
    return v;
  }
};
struct Stream {
  cudaStream_t value = nullptr;
  Stream() { cuda(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(value); }
};
struct Graph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ~Graph() {
    if (exec)
      cudaGraphExecDestroy(exec);
    if (graph)
      cudaGraphDestroy(graph);
  }
};
Tensor tensor(Buffer &buffer, const Tensor::Shape &shape,
              Tensor::Strides strides) {
  if (strides.empty())
    strides = rms_contiguous(shape);
  return Tensor(buffer.data, shape, DataType::kFloat32,
                Device(Device::Type::kNvidia), strides);
}
void check_dtypes(const sdk::Registry &registry, const std::string &id,
                  const Context &context, float eps) {
  for (auto dtype :
       {DataType::kFloat16, DataType::kBFloat16, DataType::kFloat64}) {
    Tensor input(nullptr, {2, 3}, dtype, context.device);
    Tensor weight(nullptr, {3}, dtype, context.device);
    Tensor out(nullptr, {2, 3}, dtype, context.device);
    const auto unsupported = registry.can_prepare<Contract>(
        context, {input, weight, out}, {eps}, Policy{id});
    rms_require(!unsupported &&
                    unsupported.reason ==
                        "external RMS package implements NVIDIA float32 only",
                "external dtype domain must reject, never silently skip");
  }
}
void run_case(const sdk::Registry &registry, const std::string &id,
              const SharedCase &item) {
  const auto &f = item.data;
  const RmsNormLayout il{f.input_shape, f.input_strides.empty()
                                            ? rms_contiguous(f.input_shape)
                                            : f.input_strides};
  const RmsNormLayout ol{f.output_shape, f.output_strides.empty()
                                             ? rms_contiguous(f.output_shape)
                                             : f.output_strides};
  const auto oracle =
      rms_reference(f.input, f.weight, f.initial, il, ol, item.eps);
  rms_check_output(f.expected, oracle, ol, "installed shared golden");
  Buffer x(f.input.size()), w(f.weight.size()), y(f.initial.size());
  x.put(f.input);
  w.put(f.weight);
  y.put(f.initial);
  Stream stream;
  Context context(Device(Device::Type::kNvidia));
  context.stream = stream.value;
  auto a = tensor(x, f.input_shape, f.input_strides);
  auto b = tensor(w, f.weight_shape, f.weight_strides);
  auto c = tensor(y, f.output_shape, f.output_strides);
  auto plan =
      registry.prepare<Contract>(context, {a, b, c}, {item.eps}, Policy{id});
  check_dtypes(registry, id, context, item.eps);
  rms_require(plan.provider_id() == id && plan.capture_safe(),
              "explicit external provider selection/capture");
  plan.run(context, {a, b, c});
  cuda(cudaStreamSynchronize(stream.value));
  rms_check_output(y.get(), oracle, ol, "external eager");
  rms_exact(x.get(), f.input, "external immutable input");
  rms_exact(w.get(), f.weight, "external immutable weight");
  y.put(f.initial);
  Buffer native_output(f.initial.size());
  native_output.put(f.initial);
  auto native_view = tensor(native_output, f.output_shape, f.output_strides);
  auto native = sdk::global_registry().prepare<Contract>(
      context, {a, b, native_view}, {item.eps});
  rms_require(native.provider_id().find("external.") != 0,
              "external provider changed the host default");
  rms_require(native.capture_safe(), "host RMS plan must support capture");
  Graph graph;
  cuda(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
  plan.run(context, {a, b, c});
  native.run(context, {a, b, native_view});
  cuda(cudaStreamEndCapture(stream.value, &graph.graph));
  std::size_t nodes = 0;
  cuda(cudaGraphGetNodes(graph.graph, nullptr, &nodes));
  rms_require(
      nodes == (a.numel() ? 2 : 0),
      "mixed Graph must contain one kernel per provider, or none for empty rows");
  rms_exact(y.get(), f.initial, "capture must not execute");
  rms_exact(native_output.get(), f.initial, "capture must not write native output");
  cuda(cudaGraphInstantiate(&graph.exec, graph.graph, nullptr, nullptr, 0));
  cuda(cudaGraphLaunch(graph.exec, stream.value));
  cuda(cudaStreamSynchronize(stream.value));
  rms_check_output(y.get(), oracle, ol, "external Graph replay");
  rms_check_output(native_output.get(), oracle, ol, "host Graph replay");
  Buffer rebound(f.initial.size());
  rebound.put(f.initial);
  auto rebound_view = tensor(rebound, f.output_shape, f.output_strides);
  plan.run(context, {a, b, rebound_view});
  cuda(cudaStreamSynchronize(stream.value));
  rms_check_output(rebound.get(), oracle, ol, "external address rebinding");
  x.put(f.input);
  const auto alias_oracle =
      rms_reference(f.input, f.weight, f.input, il, il, item.eps);
  auto alias =
      registry.prepare<Contract>(context, {a, b, a}, {item.eps}, Policy{id});
  alias.run(context, {a, b, a});
  cuda(cudaStreamSynchronize(stream.value));
  rms_check_output(x.get(), alias_oracle, il, "external exact alias");
  // The global native default is a separate assembly and remains untouched.
  x.put(f.input);
  y.put(f.initial);
  native.run(context, {a, b, c});
  cuda(cudaStreamSynchronize(stream.value));
  rms_check_output(y.get(), oracle, ol, "unmodified host default");
  std::cout << "PASS provider=" << id << " case=" << item.name
            << " eager graph rebind alias host_default=" << native.provider_id()
            << '\n';
}
} // namespace
int main(int argc, char **argv) {
  try {
    rms_require(argc >= 1 && argc <= 4,
                "expected count and optional host mode");
    const bool metadata = argc == 2 && std::string(argv[1]) == "--metadata-only";
    const std::size_t expected = argc >= 2 && !metadata ? std::stoul(argv[1]) : 1;
    const bool host_external = argc >= 3 && std::string(argv[2]) == "host";
    rms_require(argc < 3 || host_external, "unknown consumer mode");
    const std::size_t expected_host = argc == 4 ? std::stoul(argv[3]) : 1;
    rms_require(expected_host > 0, "host provider count must be positive");
    sdk::Registry registry;
    sdk::register_assembled_providers(registry);
    registry.set_default<Contract>(Device::Type::kNvidia, kExternalProvider);
    registry.freeze();
    const auto providers = registry.provider_ids<Contract>();
    rms_require(providers.size() == expected && expected > 0,
                "assembled provider count");
    const auto global_before = sdk::global_registry().provider_ids<Contract>();
    const auto cases = shared_cases();
    rms_require(cases.size() == 4,
                "all four installed public goldens required");
    if (metadata) {
      const Context context(Device(Device::Type::kNvidia));
      const auto view = [&context](const Tensor::Shape &shape, const Tensor::Strides &strides) {
        return Tensor(nullptr, shape, DataType::kFloat32, context.device,
                      strides.empty() ? rms_contiguous(shape) : strides);
      };
      for (const auto &item : cases) {
        const auto &f = item.data;
        const auto support = registry.can_prepare<Contract>(
            context, {view(f.input_shape, f.input_strides),
                      view(f.weight_shape, f.weight_strides),
                      view(f.output_shape, f.output_strides)},
            {item.eps}, Policy{kExternalProvider});
        rms_require(static_cast<bool>(support),
                    std::string(item.name) + ": " + support.reason);
      }
      check_dtypes(registry, kExternalProvider, context, 1e-6f);
      rms_require(std::find(global_before.begin(), global_before.end(), kExternalProvider) ==
                      global_before.end(),
                  "installed registry contains the opt-in provider");
      std::cout << "PASS metadata-only provider=" << kExternalProvider
                << " shared_cases=" << cases.size() << " rejected_dtypes=3\n";
      return 0;
    }
    cuda(cudaSetDevice(0));
    const std::vector<SharedCase> empty_cases{{"empty_batch",
                                               {{7, 8, 9},
                                                {1, 2, 3},
                                                {-37, -37, -37},
                                                {-37, -37, -37},
                                                {0, 3},
                                                {3},
                                                {0, 3},
                                                {3, 1},
                                                {1},
                                                {3, 1}},
                                               1e-6f},
                                              {"empty_head",
                                               {{7, 8, 9},
                                                {1, 2, 3},
                                                {-37, -37, -37},
                                                {-37, -37, -37},
                                                {2, 0, 3},
                                                {3},
                                                {2, 0, 3},
                                                {3, 3, 1},
                                                {1},
                                                {3, 3, 1}},
                                               1e-6f}};
    for (const auto &provider : providers)
      for (const auto &item : cases)
        run_case(registry, provider, item);
    for (const auto &provider : providers)
      for (const auto &item : empty_cases)
        run_case(registry, provider, item);
    if (host_external) {
      const auto &host = sdk::global_registry();
      rms_require(std::count(global_before.begin(), global_before.end(),
                             kExternalProvider) == 1,
                  "host must aggregate the selected external package");
      std::vector<std::string> selected;
      for (const auto &id : global_before)
        if (id.find("external.nvidia.rms_norm.") == 0)
          selected.push_back(id);
      rms_require(selected.size() == expected_host,
                  "unexpected aggregated host provider inventory");
      for (const auto &id : selected) {
        for (const auto &item : cases)
          run_case(host, id, item);
        for (const auto &item : empty_cases)
          run_case(host, id, item);
      }
      std::cout << "PASS host_external providers=" << expected_host
                << " shared_cases=" << cases.size() * expected_host
                << " explicit_policy=true\n";
      std::cout << "PASS host_external empty_cases="
                << empty_cases.size() * expected_host << '\n';
    } else {
      for (const auto &id : global_before)
        rms_require(id.find("external.") != 0,
                    "unextended host retained an external provider");
    }
    rms_require(sdk::global_registry().provider_ids<Contract>() ==
                    global_before,
                "host registry changed");
    std::cout << "PASS external_cuda providers=" << providers.size()
              << " shared_cases=" << cases.size() * providers.size()
              << " dtype=float32 qualification=false\n";
    std::cout << "PASS external_cuda empty_cases="
              << empty_cases.size() * providers.size() << '\n';
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
