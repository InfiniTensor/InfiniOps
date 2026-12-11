#include <infini/ops.h>
#ifdef METAX_GRAPH_TYPED_ATTENTION
#include <infini/ops/contracts/flash_attn_varlen_func.h>
#endif
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace infini::ops;

constexpr auto metax = Device::Type::kMetax;
constexpr auto bf16 = DataType::kBFloat16;
constexpr std::size_t query_elements = 5 * 4 * 64;
constexpr std::size_t kv_elements = 7 * 2 * 64;
using Frontier = std::vector<mcGraphNode_t>;

void require(bool yes, const char *message) {
  if (!yes) throw std::runtime_error(message);
}

void check(mcError_t status) {
  if (status != mcSuccess)
    throw std::runtime_error("MACA status " + std::to_string(int(status)) + ": " + mcGetErrorString(status));
}

void stage(const char *&current, const char *next) {
  current = next;
  std::printf("STAGE %s\n", current);
  std::fflush(stdout);
}

struct Stream {
  mcStream_t value{};
  Stream() { check(mcStreamCreateWithFlags(&value, mcStreamNonBlocking)); }
  ~Stream() { mcStreamDestroy(value); }
  Stream(const Stream &) = delete;
};

class Buffer {
 public:
  explicit Buffer(std::size_t size) : bytes_(size) { check(mcMalloc(&data, bytes_)); }
  ~Buffer() { mcFree(data); }
  Buffer(const Buffer &) = delete;

  template <class Range>
  void put(const Range &values) {
    require(values.size() * sizeof(*values.data()) == bytes_, "probe buffer size changed");
    check(mcMemcpy(data, values.data(), bytes_, mcMemcpyHostToDevice));
  }

  void bits(std::uint16_t value) {
    put(std::vector<std::uint16_t>(bytes_ / sizeof(value), value));
  }

  void expect(std::uint16_t expected, const char *purpose) const {
    std::vector<std::uint16_t> result(bytes_ / sizeof(expected));
    check(mcMemcpy(result.data(), data, bytes_, mcMemcpyDeviceToHost));
    const auto bad = std::find_if(result.begin(), result.end(), [=](auto x) { return x != expected; });
    if (bad != result.end()) {
      std::fprintf(stderr, "%s: cell %zu is 0x%04x, expected 0x%04x\n", purpose,
                   std::size_t(bad - result.begin()), unsigned(*bad), unsigned(expected));
      throw std::runtime_error(purpose);
    }
  }

  void *data{};

 private:
  std::size_t bytes_;
};

class Graph {
 public:
  explicit Graph(mcStream_t stream) : stream_(stream) {}
  ~Graph() {
    if (capturing_) cleanup("end_unfinished_capture", mcStreamEndCapture(stream_, &value));
    if (submitted_) cleanup("synchronize_outstanding_replay", mcStreamSynchronize(stream_));
    if (exec) cleanup("destroy_executable", mcGraphExecDestroy(exec));
    if (value) cleanup("destroy_graph", mcGraphDestroy(value));
  }

  Graph(const Graph &) = delete;

  void begin() {
    check(mcStreamBeginCapture(stream_, mcStreamCaptureModeRelaxed));
    capturing_ = true;
  }

  void end() {
    const auto status = mcStreamEndCapture(stream_, &value);
    capturing_ = false;
    check(status);
    require(value != nullptr, "successful end capture returned no graph");
  }

  void replay() {
    check(mcGraphLaunch(exec, stream_));
    submitted_ = true;
    check(mcStreamSynchronize(stream_));
    submitted_ = false;
  }

  void close() {
    check(mcGraphExecDestroy(exec));
    exec = nullptr;
    check(mcGraphDestroy(value));
    value = nullptr;
  }

  mcGraph_t value{};
  mcGraphExec_t exec{};

 private:
  static void cleanup(const char *operation, mcError_t status) {
    std::fprintf(stderr, "GRAPH_CLEANUP %s status=%d\n", operation, int(status));
  }

  mcStream_t stream_;
  bool capturing_ = false;
  bool submitted_ = false;
};

Frontier checkpoint(mcStream_t stream, const char *label, unsigned long long &expected_id) {
  mcStreamCaptureStatus state{};
  unsigned long long id = 0;
  mcGraph_t capturing{};
  const mcGraphNode_t *nodes = nullptr;
  std::size_t count = 0;
  const auto status = mcStreamGetCaptureInfo(stream, &state, &id, &capturing, &nodes, &count);
  std::printf("CAPTURE_INFO %s rc=%d state=%d id=%llu graph=%d frontier=%zu\n",
              label, int(status), int(state), id, capturing != nullptr, count);
  std::fflush(stdout);
  check(status);
  require(state == mcStreamCaptureStatusActive, "capture stream is not active");
  if (!expected_id) expected_id = id;
  require(expected_id == id, "stream changed capture identity");
  require(!count || nodes, "capture reported a missing frontier array");
  return count ? Frontier(nodes, nodes + count) : Frontier{};
}

void verify_topology(mcGraph_t graph, const Frontier &producer, const Frontier &attention, const Frontier &consumer) {
  std::size_t node_count = 0, edge_count = 0;
  check(mcGraphGetNodes(graph, nullptr, &node_count));
  check(mcGraphGetEdges(graph, nullptr, nullptr, &edge_count));
  std::printf("GRAPH_COUNTS nodes=%zu edges=%zu\n", node_count, edge_count);
  std::fflush(stdout);
  require(node_count > 0, "capture contains zero nodes");
  require(node_count <= 256, "graph exceeds bounded fixture size");
  std::vector<mcGraphNode_t> nodes(node_count), from(edge_count), to(edge_count);
  check(mcGraphGetNodes(graph, nodes.data(), &node_count));
  if (edge_count) check(mcGraphGetEdges(graph, from.data(), to.data(), &edge_count));
  auto index = [&](mcGraphNode_t node) {
    const auto where = std::find(nodes.begin(), nodes.end(), node);
    require(where != nodes.end(), "capture frontier or edge references an unknown final node");
    return std::size_t(where - nodes.begin());
  };
  std::size_t kernels = 0, copies = 0;
  for (std::size_t i = 0; i < node_count; ++i) {
    mcGraphNodeType type{};
    check(mcGraphNodeGetType(nodes[i], &type));
    kernels += type == mcGraphNodeTypeKernel;
    copies += type == mcGraphNodeTypeMemcpy;
    std::printf("GRAPH_NODE index=%zu type=%d\n", i, int(type));
  }
  std::vector<std::vector<bool>> reaches(node_count, std::vector<bool>(node_count));
  for (std::size_t i = 0; i < edge_count; ++i) {
    const auto a = index(from[i]), b = index(to[i]);
    reaches[a][b] = true;
    std::printf("GRAPH_EDGE from=%zu to=%zu\n", a, b);
  }
  for (std::size_t k = 0; k < node_count; ++k)
    for (std::size_t i = 0; i < node_count; ++i)
      for (std::size_t j = 0; j < node_count; ++j)
        reaches[i][j] = reaches[i][j] || (reaches[i][k] && reaches[k][j]);
  std::printf("GRAPH_TYPES kernels=%zu copies=%zu\n", kernels, copies);
  std::fflush(stdout);
  require(kernels >= 3 && edge_count >= 2, "captured graph lacks the cross-library compute and dependency chain");
  require(!producer.empty() && !attention.empty() && !consumer.empty(), "capture stage frontier is unavailable");
  for (const auto first : producer)
    for (const auto middle : attention)
      for (const auto last : consumer)
        if (reaches[index(first)][index(middle)] && reaches[index(middle)][index(last)]) {
          std::printf("GRAPH_STAGE_PATH producer=%zu attention=%zu consumer=%zu\n",
                      index(first), index(middle), index(last));
          std::fflush(stdout);
          return;
        }
  throw std::runtime_error("captured producer, linked Attention and consumer frontiers lack an ordered path");
}

void run(int ordinal, const char *&phase) {
  check(mcSetDevice(ordinal));
  char pci[32]{};
  check(mcDeviceGetPCIBusId(pci, sizeof(pci), ordinal));
  require(ordinal == 7 && std::string(pci) == "0000:3c:00.0", "unexpected physical card");
  const Device device(metax, ordinal);
  Stream work, alternate;
  mcCtx_t current{}, work_owner{}, alt_owner{};
  check(mcCtxGetCurrent(&current));
  check(mcStreamGetCtx(work.value, &work_owner));
  check(mcStreamGetCtx(alternate.value, &alt_owner));
  require(current && work.value != alternate.value && work_owner == current && alt_owner == current,
          "capture streams lack the same active native context");

  stage(phase, "prepare_fixed_slots");
  const Tensor::Shape qs{5, 4, 64}, ks{7, 2, 64};
  Buffer q(query_elements * 2), k(kv_elements * 2), seed(kv_elements * 2),
         zero(kv_elements * 2), v(kv_elements * 2), output(query_elements * 2),
         bias(query_elements * 2), consumed(query_elements * 2),
         q_offsets(3 * sizeof(std::int32_t)), k_offsets(3 * sizeof(std::int32_t));
  q.bits(0);
  k.bits(0);
  zero.bits(0);
  bias.bits(0x3f80);  // 1
  q_offsets.put(std::array<std::int32_t, 3>{0, 2, 5});
  k_offsets.put(std::array<std::int32_t, 3>{0, 4, 7});
  const Tensor query(q.data, qs, bf16, device), key(k.data, ks, bf16, device), value(v.data, ks, bf16, device);
  const Tensor producer_input(seed.data, ks, bf16, device), add_zero(zero.data, ks, bf16, device);
  const Tensor attn_out(output.data, qs, bf16, device), one(bias.data, qs, bf16, device),
               final(consumed.data, qs, bf16, device);
  const Tensor cq(q_offsets.data, {3}, DataType::kInt32, device), ck(k_offsets.data, {3}, DataType::kInt32, device);
#ifndef METAX_GRAPH_TYPED_ATTENTION
  const std::optional<Tensor> none;
  const auto args = std::make_tuple(query, key, value, cq, ck, none, none, std::int64_t{3}, std::int64_t{4},
      0.0, std::optional<double>{0.125}, true, std::vector<std::int64_t>{-1, -1}, 0.0, false, false,
      attn_out, none, none);
  auto flash_config = FlashAttnVarlenFunc::DefaultConfig(metax);
  flash_config.set_implementation_index(16);
#endif
  auto add_config = Add::DefaultConfig(metax);
  add_config.set_implementation_index(0);
  require(Add::CanMake(add_config, producer_input, add_zero, value) &&
          Add::CanMake(add_config, attn_out, one, final), "native Add rejected fixed buffers");
  auto produce = Add::Make(add_config, producer_input, add_zero, value);
  auto consume = Add::Make(add_config, attn_out, one, final);
#ifdef METAX_GRAPH_TYPED_ATTENTION
  Context context(device);
  context.stream = work.value;
  const functional::FlashAttnVarlenFuncArgs args{query, key, value, cq, ck, attn_out};
  const functional::FlashAttnVarlenFuncAttrs attrs{3, 4, 0.125, true, {-1, -1}};
  auto flash = functional::prepare_flash_attn_varlen_func_args(context, args, attrs);
  require(flash.provider_id().rfind("metax.flash_attention.linked.varlen:", 0) == 0,
          "typed dispatch chose an unexpected linked provider");
  std::printf("TYPED_PROVIDER %s\n", flash.provider_id().c_str());
  const auto workspace = [&] { return flash.workspace_size_in_bytes(); };
  const auto capture_safe = [&] { return flash.capture_safe(); };
  const auto execute_flash = [&] { flash.run(context, args); };
#else
  auto flash = std::apply([&](const auto &...items) {
    require(FlashAttnVarlenFunc::CanMake(flash_config, items...), "linked slot 16 rejected the fixed shape");
    return FlashAttnVarlenFunc::Make(flash_config, items...);
  }, args);
  flash->set_stream(work.value);
  const auto workspace = [&] { return flash->workspace_size_in_bytes(); };
  const auto capture_safe = [&] { return flash->capture_safe(); };
  const auto execute_flash = [&] {
    std::apply([&](const auto &...items) { (*flash)(items...); }, args);
  };
#endif
  auto unchanged_capture = [&] {
    require(!produce->capture_safe() && !capture_safe() && !consume->capture_safe() &&
            workspace() == 0, "fixed capture/workspace capability flags differ");
  };
  unchanged_capture();
  produce->set_stream(work.value);
  consume->set_stream(work.value);

  const auto caller = c10::cuda::getCurrentCUDAStream(ordinal);
  const auto other = c10::cuda::getStreamFromExternal(reinterpret_cast<cudaStream_t>(alternate.value),
                                                      static_cast<c10::DeviceIndex>(ordinal));
  {
    const c10::cuda::CUDAStreamGuard ambient(other);
    auto flash_on_work = [&] {
      execute_flash();
      require(c10::cuda::getCurrentCUDAStream(ordinal) == other, "linked Attention leaked its current stream");
    };
    auto reset_outputs = [&] {
      v.bits(0x4000);         // 2, stale input
      output.bits(0xc100);    // -8
      consumed.bits(0xc110);  // -9
    };

    stage(phase, "eager_control");
    seed.bits(0x40e0);  // 7
    reset_outputs();
    (*produce)(producer_input, add_zero, value);
    flash_on_work();
    (*consume)(attn_out, one, final);
    check(mcStreamSynchronize(work.value));
    v.expect(0x40e0, "eager producer");
    output.expect(0x40e0, "eager linked Attention");
    consumed.expect(0x4100, "eager consumer");

    reset_outputs();
    Graph graph(work.value);
    stage(phase, "capture_begin");
    graph.begin();
    unsigned long long id = 0;
    checkpoint(work.value, "begin", id);
    stage(phase, "capture_native_producer");
    (*produce)(producer_input, add_zero, value);
    const auto produced = checkpoint(work.value, "producer", id);
    stage(phase, "capture_linked_varlen");
    flash_on_work();
    const auto bridged = checkpoint(work.value, "linked_varlen", id);
    stage(phase, "capture_native_consumer");
    (*consume)(attn_out, one, final);
    const auto read = checkpoint(work.value, "consumer", id);
    stage(phase, "capture_end");
    graph.end();

    stage(phase, "capture_no_early_writes");
    v.expect(0x4000, "capture changed V before replay");
    output.expect(0xc100, "capture changed Attention output before replay");
    consumed.expect(0xc110, "capture changed native output before replay");
    stage(phase, "capture_topology");
    verify_topology(graph.value, produced, bridged, read);
    stage(phase, "instantiate");
    check(mcGraphInstantiate(&graph.exec, graph.value, nullptr, nullptr, 0));

    for (const auto replay : {0, 1}) {
      stage(phase, replay == 0 ? "replay_generation_7" : "replay_generation_11");
      const auto live = std::uint16_t(replay == 0 ? 0x40e0 : 0x4130);
      const auto plus_one = std::uint16_t(replay == 0 ? 0x4100 : 0x4140);
      seed.bits(live);
      reset_outputs();
      graph.replay();
      v.expect(live, "replay producer");
      output.expect(live, "replay linked Attention");
      consumed.expect(plus_one, "replay consumer");
      std::printf("REPLAY_OK generation=%d attention=%d add=%d\n",
                  replay + 1, replay == 0 ? 7 : 11, replay == 0 ? 8 : 12);
      std::fflush(stdout);
    }
    stage(phase, "graph_release");
    graph.close();
  }
  stage(phase, "caller_restore");
  require(c10::cuda::getCurrentCUDAStream(ordinal) == caller, "fixture did not restore caller stream");
  unchanged_capture();
  std::puts("GRAPH_FIXTURE_PASS frozen_capture_flags=false");
  std::fflush(stdout);
}
}  // namespace

extern "C" int run_metax_linked_attention_graph(int ordinal) {
  const char *phase = "device_admission";
  try {
    run(ordinal, phase);
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "GRAPH_FIXTURE_FAIL phase=%s error=%s\n", phase, error.what());
    return 1;
  }
}
