#include <infini/ops/contracts/attention_with_kv_cache.h>
#include <infini/ops/contracts/gemm.h>
#include <infini/ops/contracts/softmax.h>
#include <infini/ops/testing/tensor_cases.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <memory>
#include <string_view>

namespace infini::ops::examples {
INFINIOPS_INTERNAL void register_composed_attention_using_host(sdk::Registry &);
}

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_assembled_providers(Registry &);
}

namespace {
using namespace infini::ops;
using testing::nvidia_suite::check;
using Attention = contracts::FlashAttnWithKvcache;
constexpr char provider_id[] = "external.nvidia.attention_with_kv_cache.composed";
constexpr std::size_t batch = 2, queries = 3, keys = 5, heads = 4, kv_heads = 2, width = 8;
constexpr float sentinel = -37.f;

template <class Contract>
void register_metadata_child(sdk::Registry &registry, const char *id) {
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const auto &, const auto &) { return Support::Yes(); },
      [](const Context &, const auto &, const auto &) -> std::unique_ptr<sdk::Kernel<Contract>> {
        throw std::logic_error("metadata-only validation must not prepare a child");
      },
      Device::Type::kNvidia});
}

std::vector<float> values(std::size_t n, std::size_t phase) {
  std::vector<float> data(n);
  for (std::size_t i = 0; i < n; ++i)
    data[i] = float(int((i * phase + i / 7) % 29) - 14) / 16.f;
  return data;
}

// Double-precision oracle for dense GQA. The result is rounded once, after
// the weighted sum. K and V across different batches/heads are distinct.
std::vector<float> reference(const std::vector<float> &q, const std::vector<float> &k,
                             const std::vector<float> &v, double scale) {
  std::vector<float> out(q.size());
  for (std::size_t b = 0; b < batch; ++b)
    for (std::size_t x = 0; x < queries; ++x)
      for (std::size_t h = 0; h < heads; ++h) {
        const auto q_start = ((b * queries + x) * heads + h) * width;
        const auto kv_offset = [b, h](std::size_t y) {
          return ((b * keys + y) * kv_heads + h / (heads / kv_heads)) * width;
        };
        std::array<double, keys> scores{};
        for (std::size_t y = 0; y < keys; ++y) {
          for (std::size_t d = 0; d < width; ++d)
            scores[y] += double(q[q_start + d]) * k[kv_offset(y) + d];
          scores[y] *= scale;
        }
        const auto maximum = *std::max_element(scores.begin(), scores.end());
        double norm = 0;
        for (auto &score : scores) {
          score = std::exp(score - maximum);
          norm += score;
        }
        for (std::size_t d = 0; d < width; ++d) {
          double weighted = 0;
          for (std::size_t y = 0; y < keys; ++y)
            weighted += scores[y] * v[kv_offset(y) + d];
          out[q_start + d] = static_cast<float>(weighted / norm);
        }
      }
  return out;
}

testing::TensorCases fixture(const Attention::Attrs &attrs) {
  const auto q = values(batch * queries * heads * width, 3);
  const auto k = values(batch * keys * kv_heads * width, 7);
  const auto v = values(k.size(), 11);
  const auto expected = reference(q, k, v, attrs.softmax_scale.value_or(1 / std::sqrt(double(width))));
  return {
      {q, q, {batch, queries, heads, width}, {}},
      {k, k, {batch, keys, kv_heads, width}, {}},
      {v, v, {batch, keys, kv_heads, width}, {}},
      {std::vector<float>(q.size(), sentinel), expected, {batch, queries, heads, width}, {},
       true, DataType::kFloat32, 3e-6f},
  };
}

void verify_metadata(const sdk::Registry &registry, const testing::TensorCases &cases,
                     const Attention::Attrs &attrs) {
  const Context context(Device(Device::Type::kNvidia, 0));
  const auto view = [&](std::size_t i) {
    return Tensor(nullptr, cases[i].shape, cases[i].dtype, context.device);
  };
  const Attention::Args args{view(0), view(1), view(2), view(3)};
  const auto support = registry.can_prepare<Attention>(context, args, attrs, Policy{provider_id});
  if (!support)
    throw std::runtime_error(support.reason);
  auto masked = attrs;
  masked.causal = true;
  const auto invalid = registry.can_prepare<Attention>(context, args, masked, Policy{provider_id});
  if (invalid || invalid.reason.find("no masking") == std::string::npos)
    throw std::runtime_error("unsupported masking did not fail during metadata qualification");
}

struct Stream {
  cudaStream_t stream = nullptr;
  Stream() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(stream); }
  Stream(const Stream &) = delete;
};

struct Graph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exe = nullptr;
  ~Graph() {
    if (exe) cudaGraphExecDestroy(exe);
    if (graph) cudaGraphDestroy(graph);
  }
};

struct Event {
  cudaEvent_t value = nullptr;
  Event() { check(cudaEventCreate(&value)); }
  ~Event() { cudaEventDestroy(value); }
  Event(const Event &) = delete;
};

struct Measurement {
  std::size_t workspace = 0;
  float gpu_us = 0;
};

Measurement verify_device(const sdk::Registry &registry, const testing::TensorCases &cases,
                          const Attention::Attrs &attrs, bool capture) {
  Measurement result;
  testing::run_nvidia_tensor_cases(cases, [&](const auto &buffers) {
    const Attention::Args args{*buffers[0], *buffers[1], *buffers[2], *buffers[3]};
    Context context(args.q.device());
    Stream stream;
    context.stream = stream.stream;
    auto plan = registry.prepare<Attention>(context, args, attrs, Policy{provider_id});
    if (!plan.capture_safe() || plan.provider_id() != provider_id)
      throw std::runtime_error("child plans did not yield a capture-safe explicit composition");
    const auto bytes = result.workspace = plan.workspace_size_in_bytes();
    if (bytes < 2 * queries * keys * sizeof(float))
      throw std::runtime_error("composition omitted intermediate workspace");
    const auto never_wrote = [&] {
      std::vector<float> values(args.out.numel());
      testing::nvidia_suite::download(args.out.data(), values);
      if (values != cases[3].initial)
        throw std::runtime_error("output changed before submission");
    };
    bool rejected = false;
    try { plan.run(context, args); }
    catch (const std::invalid_argument &) { rejected = true; }
    if (!rejected)
      throw std::runtime_error("composition accepted missing workspace");
    never_wrote();
    context.workspace = const_cast<void *>(args.out.data());
    context.workspace_size_in_bytes = bytes;
    rejected = false;
    try { plan.run(context, args); }
    catch (const std::invalid_argument &e) {
      rejected = std::string_view(e.what()).find("workspace overlaps") != std::string_view::npos;
    }
    if (!rejected)
      throw std::runtime_error("composition accepted aliased workspace");
    never_wrote();
    auto workspace = testing::nvidia_suite::buffer(std::vector<std::uint8_t>(bytes));
    context.workspace = workspace.get();
    Graph graph;
    if (capture)
      check(cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeThreadLocal));
    plan.run(context, args);
    if (capture) {
      check(cudaStreamEndCapture(stream.stream, &graph.graph));
      std::size_t nodes = 0;
      check(cudaGraphGetNodes(graph.graph, nullptr, &nodes));
      if (nodes < 3 * batch * heads)
        throw std::runtime_error("captured graph omitted child submissions");
      never_wrote();
      check(cudaGraphInstantiate(&graph.exe, graph.graph, nullptr, nullptr, 0));
      const auto replay = [&](const testing::TensorCase &expected) {
        check(cudaGraphLaunch(graph.exe, stream.stream));
        check(cudaStreamSynchronize(stream.stream));
        std::vector<float> actual(args.out.numel());
        testing::nvidia_suite::download(args.out.data(), actual);
        const auto near = [&](float value, float golden) {
          return std::isfinite(value) && std::abs(value - golden) <= expected.absolute_tolerance;
        };
        if (!std::equal(actual.begin(), actual.end(), expected.expected.begin(),
                        expected.expected.end(), near))
          throw std::runtime_error("graph replay differs from the independent oracle");
      };
      replay(cases[3]);

      // Replay the same executable graph with new values at its bound addresses.
      const auto &initial_v = cases[2].initial;
      const auto next_v = values(initial_v.size(), 17);
      auto next_output = cases[3];
      next_output.expected = reference(cases[0].initial, cases[1].initial, next_v,
                                       attrs.softmax_scale.value_or(1 / std::sqrt(double(width))));
      if (next_output.expected == cases[3].expected)
        throw std::runtime_error("replay generations must have distinct reference outputs");
      const auto upload = [&](const Tensor &tensor, const std::vector<float> &source) {
        check(cudaMemcpyAsync(const_cast<void *>(tensor.data()), source.data(),
                              source.size() * sizeof(float), cudaMemcpyHostToDevice, stream.stream));
      };
      upload(args.v_cache, next_v);
      upload(args.out, cases[3].initial);
      replay(next_output);
      std::vector<float> actual_v(next_v.size());
      testing::nvidia_suite::download(args.v_cache.data(), actual_v);
      if (actual_v != next_v)
        throw std::runtime_error("replay mutated the read-only value cache");
      upload(args.v_cache, initial_v);
      check(cudaStreamSynchronize(stream.stream));
      std::cout << "PASS graph_replay_generations=2 nodes=" << nodes << '\n';
    }
    check(cudaStreamSynchronize(stream.stream));
    Event begin, end;
    constexpr int iterations = 32;
    check(cudaEventRecord(begin.value, stream.stream));
    for (int i = 0; i < iterations; ++i) {
      if (capture)
        check(cudaGraphLaunch(graph.exe, stream.stream));
      else
        plan.run(context, args);
    }
    check(cudaEventRecord(end.value, stream.stream));
    check(cudaEventSynchronize(end.value));
    float milliseconds = 0;
    check(cudaEventElapsedTime(&milliseconds, begin.value, end.value));
    result.gpu_us = milliseconds * 1000.f / iterations;
  });
  return result;
}
} // namespace

int main(int argc, char **argv) {
  try {
    const bool metadata_only = argc == 2 && std::string_view(argv[1]) == "--metadata-only";
    if (argc != 1 && !metadata_only) return 2;
    sdk::Registry registry;
    if (metadata_only) {
      sdk::register_assembled_providers(registry);
      register_metadata_child<contracts::Gemm>(registry, "test.metadata.gemm");
      register_metadata_child<contracts::Softmax>(registry, "test.metadata.softmax");
    } else {
      check(cudaSetDevice(0));
      infini::ops::examples::register_composed_attention_using_host(registry);
    }
    registry.freeze();
    const auto global = sdk::global_registry().provider_ids<Attention>();
    if (std::find(global.begin(), global.end(), provider_id) != global.end())
      throw std::runtime_error("the installed registry unexpectedly contains the optional package");
    for (const auto scale : {std::optional<double>{}, std::optional<double>{0.75}}) {
      Attention::Attrs attrs;
      attrs.softmax_scale = scale;
      auto cases = fixture(attrs);
      verify_metadata(registry, cases, attrs);
      if (metadata_only) continue;
      const auto eager = verify_device(registry, cases, attrs, false);
      const auto captured = verify_device(registry, cases, attrs, true);
      if (eager.workspace != captured.workspace)
        throw std::runtime_error("workspace size differs for eager and capture");
      std::cout << "PASS eager+graph scale=" << scale.value_or(1 / std::sqrt(double(width)))
                << " workspace=" << eager.workspace << " eager_us=" << eager.gpu_us
                << " graph_us=" << captured.gpu_us << '\n';
    }
    if (metadata_only)
      std::cout << "PASS metadata-only dense_gqa=2 masked_rejections=2\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
