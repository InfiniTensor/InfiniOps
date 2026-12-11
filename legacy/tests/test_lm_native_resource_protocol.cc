// Same installed public SDK source for legacy and candidate GPU resource
// semantics. These are deterministic protocol cases, not performance or LM
// qualification. No provider internals or compatibility implementation headers.
#include "lm_nvidia_fixture.h"

#include <cstring>
#include <utility>

using namespace infini::ops;
using namespace lm_nvidia_test;

namespace {

struct CapturedGraph {
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
  cudaStream_t stream{};
  bool capturing{};

  explicit CapturedGraph(cudaStream_t value) : stream(value) {}
  CapturedGraph(const CapturedGraph &) = delete;
  CapturedGraph &operator=(const CapturedGraph &) = delete;
  ~CapturedGraph() {
    if (capturing) {
      cudaGraph_t abandoned{};
      cudaStreamEndCapture(stream, &abandoned);
      if (abandoned)
        cudaGraphDestroy(abandoned);
    }
    if (executable)
      cudaGraphExecDestroy(executable);
    if (graph)
      cudaGraphDestroy(graph);
  }

  void begin() {
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal),
               "begin capture");
    capturing = true;
  }
  std::size_t end() {
    const auto status = cudaStreamEndCapture(stream, &graph);
    capturing = false;
    cuda_check(status, "end capture");
    require(graph != nullptr, "capture returned no graph");
    std::size_t nodes{};
    cuda_check(cudaGraphGetNodes(graph, nullptr, &nodes), "graph nodes");
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0),
               "graph instantiate");
    return nodes;
  }
  void replay() {
    cuda_check(cudaGraphLaunch(executable, stream), "graph replay");
    cuda_check(cudaStreamSynchronize(stream), "graph replay synchronize");
  }
};

enum class SetterMode { Fields, HandleOnly, AfterHandle };

void add_setter_graph(Suite &suite, SetterMode mode, const char *name) {
  suite.run(name, [&] {
    Stream capture, other;
    const std::vector<float> a{1, 3}, b{2, 4}, sentinel{-77, -77},
        golden{5, 11};
    Buffer<float> x(capture, a), y(capture, b), out(capture, sentinel);
    const auto xt = x.view({2}), yt = y.view({2}), ot = out.view({2});
    constexpr double alpha = 2;
    Config config;
    config.set_implementation_index(0);
    Handle handle;
    handle.set_stream(other.value);
    // Warm the native kernel before making the fresh object. This must not
    // initialize the saved Handle or raw resource fields of the tested object.
    Add::Call(handle, config, xt, yt, alpha, ot);
    other.sync();
    auto instance = Add::Make(config, xt, yt, alpha, ot);
    require(instance && instance->capture_safe(), "Add is not capture safe");
    if (mode == SetterMode::Fields) {
      instance->set_stream(capture.value);
      instance->set_workspace(nullptr);
      instance->set_workspace_size_in_bytes(0);
    } else if (mode == SetterMode::HandleOnly) {
      // Native set_handle only clones the Handle. It does not populate raw
      // stream/workspace fields for a later const no-Handle invocation.
      handle.set_stream(capture.value);
      instance->set_handle(handle);
    } else {
      (*instance)(handle, xt, yt, alpha, ot);
      other.sync();
      // A subsequent manual stream setter overrides the earlier explicit
      // invocation's raw stream while retaining the cloned Handle separately.
      instance->set_stream(capture.value);
    }
    out.upload(sentinel);
    cuda_check(cudaDeviceSynchronize(), "before capture synchronize");
    CapturedGraph graph(capture.value);
    graph.begin();
    std::as_const (*instance)(xt, yt, alpha, ot);
    cuda_check(cudaGetLastError(), "captured Add submission");
    const auto nodes = graph.end();
    cuda_check(cudaDeviceSynchronize(), "after capture synchronize");
    const auto before = out.download();
    graph.replay();
    const auto after = out.download();
    const bool captured = mode != SetterMode::HandleOnly;
    std::cout << "OBSERVATION case=" << name << " graph_nodes=" << nodes
              << " before_replay=[" << before[0] << ',' << before[1]
              << "] after_replay=[" << after[0] << ',' << after[1] << "]\n";
    require(nodes == (captured ? 1u : 0u),
            "native Add graph node count changed");
    compare(before, captured ? sentinel : golden, "before replay", 0, 0);
    compare(after, golden, "after replay", 0, 0);
    // Reset after the first replay: an empty graph must remain empty; the
    // captured graph must independently restore the arithmetic result.
    out.upload(sentinel);
    graph.replay();
    expect(out, captured ? golden : sentinel, "second replay after reset", 0,
           0);
    expect(x, a, "Add input unchanged", 0, 0);
    expect(y, b, "Add other unchanged", 0, 0);
  });
}

struct I8Fixture {
  Stream &stream;
  const std::vector<int8_t> a{1, 2, -1, 3, -2, 1, 0, 4};
  // Physical weight [N,K], exposed as column-major [K,N].
  const std::vector<int8_t> b{1,  0, 2, -1, 2, 1, 0,  1,
                              -1, 3, 2, 0,  0, 1, -2, 2};
  const std::vector<float> as{.5f, 2.f}, bs{1.f, .5f, 2.f, .25f},
      bias{1, -1, 2, -2, .5f, -.5f, 3, -3};
  const std::vector<float> sentinel = std::vector<float>(8, -77.f);
  Buffer<int8_t> aa, bb;
  Buffer<float> sa, sb, bi, out;
  std::vector<float> golden;
  std::unique_ptr<Operator<I8Gemm>> instance;
  std::unique_ptr<Storage> workspace;
  std::optional<Tensor> bias_override;

  explicit I8Fixture(Stream &s)
      : stream(s), aa(s, a), bb(s, b), sa(s, as), sb(s, bs), bi(s, bias),
        out(s, sentinel), golden(8) {
    for (int row = 0; row < 2; ++row)
      for (int col = 0; col < 4; ++col) {
        int acc = 0;
        for (int k = 0; k < 4; ++k)
          acc += int(a[row * 4 + k]) * int(b[col * 4 + k]);
        golden[row * 4 + col] = acc * as[row] * bs[col] + bias[row * 4 + col];
      }
    Config config;
    config.set_implementation_index(0);
    instance =
        I8Gemm::Make(config, out.view({2, 4}), aa.view({2, 4}), sa.view({2, 1}),
                     bb.strided({4, 4}, {1, 4}), sb.view({4, 1}),
                     std::optional<Tensor>{bi.view({2, 4})});
    require(bool(instance), "I8Gemm Make returned null");
    // Fixed original NVIDIA provider: aligned 2*4 int32 accumulators plus
    // 4 MiB cuBLAS scratch. This is genuinely nonzero caller-owned workspace.
    constexpr std::size_t expected_bytes = 256 + 4 * 1024 * 1024;
    require(instance->workspace_size_in_bytes() == expected_bytes,
            "native I8Gemm workspace size changed");
    workspace = std::make_unique<Storage>(expected_bytes + 256);
    require(reinterpret_cast<std::uintptr_t>(workspace->data) % 256 == 0,
            "CUDA allocation is not 256-byte aligned");
    restore();
  }

  void restore() {
    bias_override.reset();
    instance->set_stream(stream.value);
    instance->set_workspace(workspace->data);
    instance->set_workspace_size_in_bytes(instance->workspace_size_in_bytes());
  }
  void invoke() const {
    std::as_const (*instance)(
        out.view({2, 4}), aa.view({2, 4}), sa.view({2, 1}),
        bb.strided({4, 4}, {1, 4}), sb.view({4, 1}),
        bias_override ? bias_override : std::optional<Tensor>{bi.view({2, 4})});
  }
  void verify_inputs() const {
    expect(aa, a, "I8Gemm input A");
    expect(bb, b, "I8Gemm input B");
    expect(sa, as, "I8Gemm scale A", 0, 0);
    expect(sb, bs, "I8Gemm scale B", 0, 0);
    expect(bi, bias, "I8Gemm bias", 0, 0);
    if (bias_override) {
      std::vector<float> actual(bias.size());
      cuda_check(cudaMemcpyAsync(actual.data(), bias_override->data(),
                                 actual.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream.value),
                 "download aliased bias");
      stream.sync();
      compare(actual, bias, "rejected I8Gemm must not write bias", 0, 0);
    }
  }
  void succeeds() {
    out.upload(sentinel);
    invoke();
    stream.sync();
    expect(out, golden, "I8Gemm const no-Handle result", 0, 0);
    verify_inputs();
  }
  void rejects(const char *message) {
    out.upload(sentinel);
    bool rejected = false;
    try {
      invoke();
    } catch (const std::invalid_argument &error) {
      require(std::strcmp(error.what(), message) == 0,
              std::string("wrong native rejection: ") + error.what());
      rejected = true;
      std::cout << "OBSERVATION native_exception=std::invalid_argument message="
                << error.what() << '\n';
    }
    require(rejected, "invalid I8Gemm workspace was accepted");
    stream.sync();
    expect(out, sentinel, "rejected I8Gemm must not write output", 0, 0);
    verify_inputs();
    restore();
    succeeds();
  }
};

void workspace_cases(Suite &suite) {
  constexpr const char *aligned = "I8Gemm requires aligned caller workspace";
  suite.run("i8_manual_fields_const_no_handle", [&] {
    I8Fixture f(suite.stream);
    std::cout << "OBSERVATION workspace_bytes="
              << f.instance->workspace_size_in_bytes() << " alignment=256\n";
    f.succeeds();
    f.succeeds();
  });
  suite.run("i8_null_workspace_reject_and_recover", [&] {
    I8Fixture f(suite.stream);
    f.instance->set_workspace(nullptr);
    f.rejects(aligned);
  });
  suite.run("i8_short_workspace_reject_and_recover", [&] {
    I8Fixture f(suite.stream);
    f.instance->set_workspace_size_in_bytes(
        f.instance->workspace_size_in_bytes() - 1);
    f.rejects(aligned);
  });
  suite.run("i8_unaligned_workspace_reject_and_recover", [&] {
    I8Fixture f(suite.stream);
    f.instance->set_workspace(static_cast<char *>(f.workspace->data) + 1);
    f.rejects(aligned);
  });
  suite.run("i8_output_workspace_alias_reject_and_recover", [&] {
    I8Fixture f(suite.stream);
    f.instance->set_workspace(f.out.storage.data);
    f.rejects("I8Gemm workspace aliases tensor");
  });
  suite.run("i8_bias_workspace_alias_reject_and_recover", [&] {
    I8Fixture f(suite.stream);
    // Store bias inside the real full-sized scratch allocation. Using a tiny
    // ordinary bias allocation as a claimed 4 MiB workspace could also overlap
    // neighboring tensors and fail an earlier, different native guard.
    cuda_check(cudaMemcpyAsync(f.workspace->data, f.bias.data(),
                               f.bias.size() * sizeof(float),
                               cudaMemcpyHostToDevice, f.stream.value),
               "initialize workspace-aliased bias");
    f.stream.sync();
    f.bias_override.emplace(f.workspace->data, Tensor::Shape{2, 4},
                            DataType::kFloat32,
                            Device(Device::Type::kNvidia, 0));
    f.rejects("I8Gemm workspace aliases bias");
  });
}

void default_config_errors(Suite &suite) {
  const auto rejects = [](const auto &call, const char *message) {
    bool rejected = false;
    try {
      call();
    } catch (const std::invalid_argument &error) {
      require(std::strcmp(error.what(), message) == 0,
              std::string("wrong DefaultConfig rejection: ") + error.what());
      rejected = true;
      std::cout << "OBSERVATION native_exception=std::invalid_argument message="
                << error.what() << '\n';
    }
    require(rejected, "unsupported DefaultConfig was accepted");
  };
  // These two different states belong to the fixed CPU/NVIDIA LM profile:
  // Cambricon is disabled, whereas Bicubic exposes an API but no NVIDIA slot.
  suite.run("default_config_disabled_device_error", [&] {
    rejects([] { (void)Add::DefaultConfig(Device::Type::kCambricon); },
            "operator device is not enabled");
  });
  suite.run("default_config_enabled_device_without_provider_error", [&] {
    rejects(
        [] { (void)UpsampleBicubic2d::DefaultConfig(Device::Type::kNvidia); },
        "operator has no active implementation for this device");
  });
}

} // namespace

int main() {
  try {
    cuda_check(cudaSetDevice(0), "select NVIDIA device");
    Suite suite;
    add_setter_graph(suite, SetterMode::Fields, "add_manual_fields_graph");
    add_setter_graph(suite, SetterMode::HandleOnly,
                     "add_set_handle_only_graph");
    add_setter_graph(suite, SetterMode::AfterHandle,
                     "add_fields_after_handle_graph");
    workspace_cases(suite);
    default_config_errors(suite);
    require(suite.passed.size() + suite.failed.size() == 11,
            "resource protocol case inventory mismatch");
    std::cout << "SUMMARY resource_protocol_cases=11 passed="
              << suite.passed.size() << " failed=" << suite.failed.size()
              << " full_sdk_qualified=false\n";
    return suite.failed.empty() ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << "FATAL " << error.what() << '\n';
    return 2;
  }
}
