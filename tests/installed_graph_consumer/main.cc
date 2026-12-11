// Same public-API source for the fixed old SDK and candidate installed SDK.
// No internal provider headers, private registration, or graph executor.
#include <cuda_runtime_api.h>
#include <infini/ops.h>
#ifdef GRAPH_ENABLE_MODERN
#include <infini/ops/functional.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace infini::ops;
constexpr std::size_t M = 3, K = 8, N = 16;
constexpr float poison_value = -17711.5f;
constexpr float captured_gemm_alpha = 1.25f, captured_eps = .25f;
constexpr double captured_add_alpha = .5;

void require(bool value, const std::string &message) {
  if (!value)
    throw std::runtime_error(message);
}
void cuda_check(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
}
struct Stream {
  cudaStream_t value{};
  Stream() {
    cuda_check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking),
               "create nondefault stream");
    require(value != nullptr, "default stream is forbidden in this fixture");
  }
  ~Stream() {
    if (value) {
      cudaStreamSynchronize(value);
      cudaStreamDestroy(value);
    }
  }
  Stream(const Stream &) = delete;
  Stream &operator=(const Stream &) = delete;
  void sync() const {
    cuda_check(cudaGetLastError(), "last CUDA error");
    cuda_check(cudaStreamSynchronize(value), "stream completion");
  }
};
struct Storage {
  void *data{};
  std::size_t bytes{};
  explicit Storage(std::size_t size) : bytes(size) {
    if (bytes)
      cuda_check(cudaMalloc(&data, bytes), "allocate persistent storage");
  }
  ~Storage() {
    if (data)
      cudaFree(data);
  }
  Storage(const Storage &) = delete;
  Storage &operator=(const Storage &) = delete;
};
struct Buffer {
  Storage storage;
  std::size_t count;
  Stream &stream;
  Buffer(Stream &s, std::size_t size)
      : storage(size * sizeof(float)), count(size), stream(s) {}
  void upload(const std::vector<float> &host) {
    require(host.size() == count, "upload size mismatch");
    cuda_check(cudaMemcpyAsync(storage.data, host.data(), storage.bytes,
                               cudaMemcpyHostToDevice, stream.value),
               "upload");
    // The caller's host vector may die on return; complete its transfer here.
    stream.sync();
  }
  std::vector<float> download() const {
    std::vector<float> result(count);
    cuda_check(cudaMemcpyAsync(result.data(), storage.data, storage.bytes,
                               cudaMemcpyDeviceToHost, stream.value),
               "download");
    stream.sync();
    return result;
  }
  void poison() { upload(std::vector<float>(count, poison_value)); }
  Tensor view(const Tensor::Shape &shape, const Device &device) const {
    return Tensor(storage.data, shape, DataType::kFloat32, device);
  }
};
struct Buffers {
  Buffer a, b, weight, residual, gemm, norm, out;
  explicit Buffers(Stream &stream)
      : a(stream, M * K), b(stream, K * N), weight(stream, N),
        residual(stream, M * N), gemm(stream, M * N), norm(stream, M * N),
        out(stream, M * N) {}
  void poison() {
    gemm.poison();
    norm.poison();
    out.poison();
  }
};
struct Views {
  Tensor a, b, weight, residual, gemm, norm, out;
  Views(const Buffers &buffers, const Device &device)
      : a(buffers.a.view({M, K}, device)), b(buffers.b.view({K, N}, device)),
        weight(buffers.weight.view({N}, device)),
        residual(buffers.residual.view({M, N}, device)),
        gemm(buffers.gemm.view({M, N}, device)),
        norm(buffers.norm.view({M, N}, device)),
        out(buffers.out.view({M, N}, device)) {}
};
struct Input {
  std::vector<float> a, b, weight, residual;
  explicit Input(int phase) : a(M * K), b(K * N), weight(N), residual(M * N) {
    for (std::size_t i = 0; i < a.size(); ++i)
      a[i] = float(int((i * 7 + phase * 3) % 19) - 9) / 8.f;
    for (std::size_t i = 0; i < b.size(); ++i)
      b[i] = float(int((i * 5 + phase * 7) % 23) - 11) / 16.f;
    for (std::size_t i = 0; i < weight.size(); ++i)
      weight[i] = .5f + float((i * 3 + phase) % 9) / 8.f;
    for (std::size_t i = 0; i < residual.size(); ++i)
      residual[i] = float(int((i * 11 + phase) % 17) - 8) / 16.f;
  }
  void upload(Buffers &buffers) const {
    buffers.a.upload(a);
    buffers.b.upload(b);
    buffers.weight.upload(weight);
    buffers.residual.upload(residual);
  }
};
struct Expected {
  std::vector<float> gemm, norm, out;
};
Expected reference(const Input &input, float alpha, float eps,
                   double add_alpha) {
  Expected result{std::vector<float>(M * N), std::vector<float>(M * N),
                  std::vector<float>(M * N)};
  // Independent host matrix product and normalization, not a provider result.
  for (std::size_t row = 0; row < M; ++row) {
    for (std::size_t col = 0; col < N; ++col) {
      long double sum = 0;
      for (std::size_t k = 0; k < K; ++k)
        sum += static_cast<long double>(input.a[row * K + k]) *
               input.b[k * N + col];
      result.gemm[row * N + col] = static_cast<float>(sum * alpha);
    }
    long double squares = 0;
    for (std::size_t col = 0; col < N; ++col) {
      const long double value = result.gemm[row * N + col];
      squares += value * value;
    }
    const long double inverse = 1 / std::sqrt(squares / N + eps);
    for (std::size_t col = 0; col < N; ++col) {
      const auto i = row * N + col;
      result.norm[i] =
          static_cast<float>(result.gemm[i] * inverse * input.weight[col]);
      result.out[i] =
          static_cast<float>(result.norm[i] + add_alpha * input.residual[i]);
    }
  }
  return result;
}
void compare(const std::vector<float> &actual,
             const std::vector<float> &expected, const std::string &label,
             bool exact = false) {
  require(actual.size() == expected.size(), label + ": size differs");
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const auto tolerance = exact ? 0.0 : 3e-5 + 3e-5 * std::abs(expected[i]);
    require(std::isfinite(actual[i]) &&
                std::abs(actual[i] - expected[i]) <= tolerance,
            label + ": oracle mismatch at " + std::to_string(i));
  }
}
void record(const std::string &phase, const char *stage,
            const std::vector<float> &values) {
  std::cout << "DATA " << phase << ' ' << stage;
  for (float value : values) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    std::cout << ' ' << std::hex << std::setfill('0') << std::setw(8) << bits;
  }
  std::cout << std::dec << '\n';
}
void verify(Buffers &buffers, const Input &input, const Expected &expected,
            const std::string &phase) {
  const auto gemm = buffers.gemm.download(), norm = buffers.norm.download(),
             out = buffers.out.download();
  compare(gemm, expected.gemm, phase + " Gemm");
  compare(norm, expected.norm, phase + " RMS");
  compare(out, expected.out, phase + " Add");
  compare(buffers.a.download(), input.a, "input A modified", true);
  compare(buffers.b.download(), input.b, "input B modified", true);
  compare(buffers.weight.download(), input.weight, "weight modified", true);
  compare(buffers.residual.download(), input.residual, "residual modified",
          true);
  record(phase, "gemm", gemm);
  record(phase, "rms", norm);
  record(phase, "add", out);
}
void still_poisoned(Buffers &buffers, const std::string &label) {
  const std::vector<float> expected(M * N, poison_value);
  compare(buffers.gemm.download(), expected, label + " Gemm", true);
  compare(buffers.norm.download(), expected, label + " RMS", true);
  compare(buffers.out.download(), expected, label + " Add", true);
}

struct HandleCounts {
  unsigned clones = 0, allocations = 0;
};
struct PreparedHandle : Handle {
  std::shared_ptr<HandleCounts> counts;
  explicit PreparedHandle(std::shared_ptr<HandleCounts> counters)
      : counts(std::move(counters)) {}
  std::unique_ptr<Handle> Clone() const override {
    ++counts->clones;
    return std::make_unique<PreparedHandle>(*this);
  }
  WorkspaceLease acquire_workspace(std::size_t) const override {
    ++counts->allocations;
    throw std::runtime_error("unexpected workspace allocator callback");
  }
  void bind(const Stream &stream, const Storage &workspace) {
    set_stream(stream.value);
    set_workspace(workspace.data);
    set_workspace_size_in_bytes(workspace.bytes);
  }
};
// Declared after all plans/workspaces but before any submission. On exceptions
// it completes outstanding work before any of those owners can be destroyed.
struct CompletionFence {
  cudaStream_t stream;
  ~CompletionFence() { cudaStreamSynchronize(stream); }
};
struct Graph {
  cudaStream_t stream;
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
  bool capturing = false;
  std::vector<std::vector<cudaGraphNode_t>> stages;
  std::set<cudaGraphNode_t> seen;
  explicit Graph(cudaStream_t value) : stream(value) {}
  ~Graph() {
    if (capturing) {
      cudaGraph_t abandoned{};
      cudaStreamEndCapture(stream, &abandoned);
      if (abandoned)
        cudaGraphDestroy(abandoned);
    }
    cudaStreamSynchronize(stream);
    if (executable)
      cudaGraphExecDestroy(executable);
    if (graph)
      cudaGraphDestroy(graph);
  }
  Graph(const Graph &) = delete;
  Graph &operator=(const Graph &) = delete;
  void begin(cudaStreamCaptureMode mode) {
    cuda_check(cudaStreamBeginCapture(stream, mode), "begin mixed capture");
    capturing = true;
  }
  void stage(const char *name) {
    cudaStreamCaptureStatus status;
    unsigned long long id{};
    cudaGraph_t live{};
    cuda_check(cudaStreamGetCaptureInfo_v2(stream, &status, &id, &live, nullptr,
                                           nullptr),
               "capture graph identity");
    require(status == cudaStreamCaptureStatusActive && live,
            "capture stopped before stage boundary");
    std::size_t count{};
    cuda_check(cudaGraphGetNodes(live, nullptr, &count), "capture node count");
    std::vector<cudaGraphNode_t> nodes(count), kernels;
    cuda_check(cudaGraphGetNodes(live, nodes.data(), &count), "capture nodes");
    for (auto node : nodes) {
      if (seen.insert(node).second) {
        cudaGraphNodeType type;
        cuda_check(cudaGraphNodeGetType(node, &type), "node type");
        // No host or child-graph substitution is silently counted as a direct
        // kernel in this deliberately bounded single-stream fixture.
        require(type != cudaGraphNodeTypeHost && type != cudaGraphNodeTypeGraph,
                "unexpected host/child graph node in direct-kernel fixture");
        require(type != cudaGraphNodeTypeMemAlloc &&
                    type != cudaGraphNodeTypeMemFree,
                "unexpected device allocation/free node during capture");
        if (type == cudaGraphNodeTypeKernel)
          kernels.push_back(node);
      }
    }
    require(!kernels.empty(), std::string(name) + " stage enqueued no kernel");
    stages.push_back(std::move(kernels));
  }
  bool reachable(cudaGraphNode_t from, cudaGraphNode_t to,
                 const std::vector<cudaGraphNode_t> &sources,
                 const std::vector<cudaGraphNode_t> &targets) const {
    std::set<cudaGraphNode_t> visited{from};
    std::vector<cudaGraphNode_t> work{from};
    while (!work.empty()) {
      const auto node = work.back();
      work.pop_back();
      if (node == to)
        return true;
      for (std::size_t i = 0; i < sources.size(); ++i)
        if (sources[i] == node && visited.insert(targets[i]).second)
          work.push_back(targets[i]);
    }
    return false;
  }
  void finish() {
    const auto status = cudaStreamEndCapture(stream, &graph);
    capturing = false;
    cuda_check(status, "end mixed capture");
    require(graph && stages.size() == 3, "missing captured stages");
    std::size_t node_count{}, edge_count{};
    cuda_check(cudaGraphGetNodes(graph, nullptr, &node_count), "final nodes");
    cuda_check(cudaGraphGetEdges(graph, nullptr, nullptr, &edge_count),
               "final edges");
    std::vector<cudaGraphNode_t> sources(edge_count), targets(edge_count);
    cuda_check(
        cudaGraphGetEdges(graph, sources.data(), targets.data(), &edge_count),
        "read graph dependencies");
    require(node_count == seen.size() && node_count >= 3 && edge_count >= 2,
            "graph is empty or missing dependencies");
    for (std::size_t stage = 1; stage < stages.size(); ++stage)
      for (auto current : stages[stage]) {
        const bool dependent =
            std::any_of(stages[stage - 1].begin(), stages[stage - 1].end(),
                        [&](auto prior) {
                          return reachable(prior, current, sources, targets);
                        });
        require(dependent, "missing Gemm->RMS->Add dependency");
      }
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
               "instantiate mixed graph");
    std::cout << "GRAPH nodes=" << node_count << " edges=" << edge_count
              << " gemm_kernels=" << stages[0].size()
              << " rms_kernels=" << stages[1].size()
              << " add_kernels=" << stages[2].size()
              << " dependency_paths=verified\n";
  }
  void replay() {
    cuda_check(cudaGraphLaunch(executable, stream), "graph launch");
    cuda_check(cudaStreamSynchronize(stream), "graph completion");
  }
};

struct Options {
  std::string mode = "legacy", capture_mode = "relaxed", provider;
  std::string invocation = "saved-fields";
  int device = 0;
  bool omit_rms = false;
};
Options parse(int argc, char **argv) {
  Options result;
  for (int i = 1; i < argc; i += 2) {
    require(i + 1 < argc, "every option needs a value");
    const std::string key = argv[i], value = argv[i + 1];
    if (key == "--mode")
      result.mode = value;
    else if (key == "--capture-mode")
      result.capture_mode = value;
    else if (key == "--provider")
      result.provider = value;
    else if (key == "--invocation")
      result.invocation = value;
    else if (key == "--device")
      result.device = std::stoi(value);
    else if (key == "--negative" && value == "omit-rms")
      result.omit_rms = true;
    else
      throw std::invalid_argument("unknown option: " + key);
  }
  require(result.mode == "legacy" || result.mode == "modern" ||
              result.mode == "external",
          "unknown interface mode");
  require(result.capture_mode == "relaxed" ||
              result.capture_mode == "thread-local",
          "unknown capture mode");
  require((result.mode == "external") == !result.provider.empty(),
          "only external mode requires an exact provider ID");
  require(result.invocation == "saved-fields" ||
              result.invocation == "explicit-handle",
          "unknown legacy invocation form");
#ifndef GRAPH_ENABLE_MODERN
  require(result.mode == "legacy", "modern API was not compiled");
#endif
  return result;
}

void run(const Options &options) {
  cuda_check(cudaSetDevice(options.device), "select CUDA device");
  char pci[64]{};
  cuda_check(cudaDeviceGetPCIBusId(pci, sizeof(pci), options.device),
             "device identity");
  std::cout << "CONFIG mode=" << options.mode
            << " capture=" << options.capture_mode
            << " invocation=" << options.invocation
            << " device=" << options.device << " pci=" << pci
            << " shape=3x8x16 dtype=float32"
            << " gemm_slot=0 precision=FullFp32 add_slot=0\n";
  const Device device(Device::Type::kNvidia, options.device);
  Stream stream;
  Buffers original(stream), rebound(stream);
  const Views views(original, device), other(rebound, device);
  Input initial(0);
  initial.upload(original);
  original.poison();
  rebound.poison();
  GemmConfig gemm_config(GemmConfig::Fp32Precision::FullFp32);
  gemm_config.set_implementation_index(0);
  Config config;
  config.set_implementation_index(0);
  std::optional<Tensor> no_bias;
  const std::optional<float> beta = 0;
  const std::optional<int> trans_a = 0, trans_b = 0;
  std::optional<float> alpha = captured_gemm_alpha;
  float epsilon = captured_eps;
  double add_alpha = captured_add_alpha;
  require(Gemm::CanMake(gemm_config, views.a, views.b, no_bias, alpha, beta,
                        trans_a, trans_b, views.gemm),
          "Gemm cannot prepare fixture");
  auto gemm = Gemm::Make(gemm_config, views.a, views.b, no_bias, alpha, beta,
                         trans_a, trans_b, views.gemm);
  auto add =
      Add::Make(config, views.norm, views.residual, add_alpha, views.out);
  std::unique_ptr<Operator<RmsNorm>> legacy_rms;
#ifdef GRAPH_ENABLE_MODERN
  using Contract = contracts::RmsNorm;
  std::optional<sdk::Plan<Contract>> modern_rms;
  Context context(device);
  context.stream = stream.value;
  unsigned modern_allocations = 0;
  context.acquire_workspace = [&](std::size_t) -> WorkspaceLease {
    ++modern_allocations;
    throw std::runtime_error("unexpected modern allocator callback");
  };
  if (options.mode != "legacy") {
    auto &registry = sdk::global_registry();
    const auto ids = registry.provider_ids<Contract>(device.type());
    if (options.mode == "external")
      require(std::find(ids.begin(), ids.end(), options.provider) != ids.end(),
              "unknown RMS provider before enqueue");
    const Policy policy{options.provider};
    require(static_cast<bool>(registry.can_prepare<Contract>(
                context, {views.gemm, views.weight, views.norm}, {epsilon},
                policy)),
            "canonical RMS cannot prepare fixture");
    modern_rms.emplace(registry.prepare<Contract>(
        context, {views.gemm, views.weight, views.norm}, {epsilon}, policy));
    std::cout << "RMS provider=" << modern_rms->provider_id()
              << " registry=installed-global contract=" << Contract::hash
              << '\n';
  } else
#endif
  {
    require(
        RmsNorm::CanMake(config, views.gemm, views.weight, epsilon, views.norm),
        "legacy RMS cannot prepare fixture");
    legacy_rms =
        RmsNorm::Make(config, views.gemm, views.weight, epsilon, views.norm);
    std::cout << "RMS provider=legacy-slot-0 registry=installed-host\n";
  }
  require(gemm && add && gemm->capture_safe() && add->capture_safe(),
          "Gemm/Add does not declare capture support");
  std::size_t rms_bytes{};
  if (legacy_rms) {
    require(legacy_rms->capture_safe(), "legacy RMS is not capture safe");
    rms_bytes = legacy_rms->workspace_size_in_bytes();
  }
#ifdef GRAPH_ENABLE_MODERN
  else {
    require(modern_rms->capture_safe(), "canonical RMS is not capture safe");
    rms_bytes = modern_rms->workspace_size_in_bytes();
  }
#endif
  Storage gemm_workspace(gemm->workspace_size_in_bytes()),
      rms_workspace(rms_bytes), add_workspace(add->workspace_size_in_bytes());
  auto counts = std::make_shared<HandleCounts>();
  PreparedHandle gemm_handle(counts), rms_handle(counts), add_handle(counts);
  gemm_handle.bind(stream, gemm_workspace);
  rms_handle.bind(stream, rms_workspace);
  add_handle.bind(stream, add_workspace);
#ifdef GRAPH_ENABLE_MODERN
  context.workspace = rms_workspace.data;
  context.workspace_size_in_bytes = rms_workspace.bytes;
#endif
  CompletionFence completion{stream.value};
  // Prepare cloned handles, cuBLAS state and all native launch paths BEFORE
  // capture. No Call/cache selection is used during graph recording/replay.
  (*gemm)(static_cast<const Handle &>(gemm_handle), views.a, views.b, no_bias,
          alpha, beta, trans_a, trans_b, views.gemm);
  if (legacy_rms)
    (*legacy_rms)(static_cast<const Handle &>(rms_handle), views.gemm,
                  views.weight, epsilon, views.norm);
#ifdef GRAPH_ENABLE_MODERN
  else
    modern_rms->run(context, {views.gemm, views.weight, views.norm});
#endif
  (*add)(static_cast<const Handle &>(add_handle), views.norm, views.residual,
         add_alpha, views.out);
  stream.sync();
  verify(
      original, initial,
      reference(initial, captured_gemm_alpha, captured_eps, captured_add_alpha),
      "warmup");
  const auto clones_before_capture = counts->clones;
  const bool explicit_handle = options.invocation == "explicit-handle";
  const unsigned expected_capture_clones =
      explicit_handle ? (legacy_rms ? 3u : 2u) : 0u;
  const auto submit_gemm = [&](const Views &v) {
    if (explicit_handle)
      (*gemm)(static_cast<const Handle &>(gemm_handle), v.a, v.b, no_bias,
              alpha, beta, trans_a, trans_b, v.gemm);
    else
      std::as_const (*gemm)(v.a, v.b, no_bias, alpha, beta, trans_a, trans_b,
                            v.gemm);
  };
  const auto submit_rms = [&](const Views &v) {
    if (legacy_rms) {
      if (explicit_handle)
        (*legacy_rms)(static_cast<const Handle &>(rms_handle), v.gemm, v.weight,
                      epsilon, v.norm);
      else
        std::as_const (*legacy_rms)(v.gemm, v.weight, epsilon, v.norm);
    }
#ifdef GRAPH_ENABLE_MODERN
    else
      modern_rms->run(context, {v.gemm, v.weight, v.norm});
#endif
  };
  const auto submit_add = [&](const Views &v) {
    if (explicit_handle)
      (*add)(static_cast<const Handle &>(add_handle), v.norm, v.residual,
             add_alpha, v.out);
    else
      std::as_const (*add)(v.norm, v.residual, add_alpha, v.out);
  };
  original.poison();
  Graph graph(stream.value); // Dies before every Plan, workspace and backing.
  graph.begin(options.capture_mode == "relaxed"
                  ? cudaStreamCaptureModeRelaxed
                  : cudaStreamCaptureModeThreadLocal);
  submit_gemm(views);
  graph.stage("Gemm");
  if (!options.omit_rms)
    submit_rms(views);
  graph.stage("RMS"); // The omit-rms negative must fail HERE, without replay.
  submit_add(views);
  graph.stage("Add");
  graph.finish();
  stream.sync();
  still_poisoned(original, "capture executed work before replay");
  require(counts->clones == clones_before_capture + expected_capture_clones &&
              !counts->allocations,
          "capture changed the selected Handle/workspace protocol");
  std::cout << "CAPTURE host_handle_clones=" << expected_capture_clones
            << " workspace_callbacks=" << counts->allocations << '\n';

  // Host arguments are captured values, not device-resident dynamic scalars.
  alpha = 2.f;
  epsilon = .75f;
  add_alpha = 1.5;
  const auto frozen_reference =
      reference(initial, captured_gemm_alpha, captured_eps, captured_add_alpha);
  const auto changed_reference = reference(initial, *alpha, epsilon, add_alpha);
  bool scalar_sensitive = false;
  for (std::size_t i = 0; i < M * N; ++i)
    scalar_sensitive |=
        std::abs(frozen_reference.out[i] - changed_reference.out[i]) > .01f;
  require(scalar_sensitive,
          "fixture does not distinguish changed host scalars");
  for (int phase = 0; phase < 2; ++phase) {
    Input input(phase);
    input.upload(original); // Same captured device addresses, different data.
    original.poison();
    graph.replay();
    verify(
        original, input,
        reference(input, captured_gemm_alpha, captured_eps, captured_add_alpha),
        "replay" + std::to_string(phase));
  }
  require(counts->clones == clones_before_capture + expected_capture_clones,
          "GraphExec replay unexpectedly invoked host Handle code");
  // Eager address rebinding is deliberately outside graph capture. It does
  // not update the addresses or host scalar values already in GraphExec.
  Input input2(2);
  input2.upload(rebound);
  rebound.poison();
  original.poison();
  submit_gemm(other);
  submit_rms(other);
  submit_add(other);
  stream.sync();
  verify(
      rebound, input2,
      reference(input2, *alpha, legacy_rms ? epsilon : captured_eps, add_alpha),
      "eager_rebound");
  still_poisoned(original, "eager rebind wrote captured addresses");
  const auto rebound_before_replay = rebound.out.download();
  Input input3(3);
  input3.upload(original);
  original.poison();
  graph.replay();
  verify(
      original, input3,
      reference(input3, captured_gemm_alpha, captured_eps, captured_add_alpha),
      "replay2_after_rebind");
  compare(rebound.out.download(), rebound_before_replay,
          "old graph unexpectedly updated rebound addresses", true);
  require(counts->clones ==
                  clones_before_capture + 2 * expected_capture_clones &&
              !counts->allocations,
          "prepared execution changed Handle/workspace protocol");
#ifdef GRAPH_ENABLE_MODERN
  require(modern_allocations == 0, "modern execution used transient allocator");
#endif
#ifdef __linux__
  std::ifstream maps("/proc/self/maps");
  require(static_cast<bool>(maps), "cannot record loaded SDK libraries");
  std::string line;
  std::set<std::string> libraries;
  while (std::getline(maps, line)) {
    const auto slash = line.find('/');
    if (slash != std::string::npos &&
        (line.find("libinfiniops", slash) != std::string::npos ||
         line.find("libinfinirt", slash) != std::string::npos))
      libraries.insert(line.substr(slash));
  }
  require(libraries.size() >= 2, "loaded Ops/RT identity missing");
  for (const auto &library : libraries)
    std::cout << "LIBRARY " << library << '\n';
#endif
  std::cout << "PASS mixed_graph mode=" << options.mode
            << " capture=" << options.capture_mode
            << " invocation=" << options.invocation
            << " replays=3 observations=15 capture_no_execute=1"
            << " scalars_frozen=1 rebind_does_not_update_graph=1"
            << " no_retry=1 no_capture_allocator=1\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    run(parse(argc, argv));
    return 0;
  } catch (const std::exception &error) {
    // Fail once. No post-enqueue fallback, recapture, or eager retry.
    std::cerr << "FAIL mixed_graph " << error.what() << '\n';
    return 2;
  }
}
