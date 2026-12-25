#include <c10/util/ScopeExit.h>
#include <infini/ops.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>

#include <infini/ascend/graph.hpp>

#include "../src/torch/ascend/decode_context.hpp"

namespace infini::ops::ascend310p {
namespace {
// The graph executor calls the same C++ implementations directly. Standalone
// operators must restore the caller's plan even if argument validation fails.
struct PlanScope {
  DecodePlan saved = plan;
  explicit PlanScope(DecodePlan mode) { configure_decode(mode); }
  ~PlanScope() { configure_decode(saved); }
};

T DecodeLinear(T input, T weight) {
  PlanScope scope(SmallBatch);
  return gemm(input, weight);
}

std::vector<T> JointProjection(T input, T weight, T q_norm, T k_norm) {
  PlanScope scope(SmallBatch);
  return project_joint(input, weight, q_norm, k_norm);
}

std::tuple<T, T> DecodeAddRmsNorm(T input, T residual, T weight) {
  PlanScope scope(SmallBatch);
  T output = residual_rms(input, residual, weight);
  return {output, residual};
}

T CompressedMlaDecode(T q, T latent, T pe, T cache, T slots, T phase, T mask,
                      T wk, T wv) {
  PlanScope scope(LargeBatch);
  constexpr int batch = 16;
  CheckTensor(phase, at::kFloat, {batch, 1, 32}, "rotary phase");
  CheckTensor(mask, at::kHalf, {batch, 1, 1, 256}, "MLA mask");
  CheckTensor(wk, at::kHalf, {40, 64, 256}, "MLA key projection");
  CheckTensor(wv, at::kHalf, {40, 256, 64}, "MLA value projection");
  for (const auto& input : {q, latent, pe, slots, phase, mask, wk, wv}) {
    TORCH_CHECK(!cache.is_alias_of(input), "MLA cache must not alias inputs");
  }
  Step step{};
  step.b = batch;
  step.t = 1;
  step.ix = slots;
  step.c = phase.narrow(2, 0, 16);
  step.s = phase.narrow(2, 16, 16);
  step.mask = mask;
  Cache kv{cache, {}};
  return mla_attention(q, latent, pe, {}, wk, wv, kv, step);
}

}  // namespace
}  // namespace infini::ops::ascend310p

namespace ops = infini::ops::ascend310p;
using ops::T;
namespace rt = infini::rt::runtime;
namespace api_graph = infini::ops::ascend::graph;
namespace {
thread_local api_graph::Plan plan = api_graph::Plan::Standard;

struct TestGraph {
  api_graph::Storage storage;
  rt::Graph graph = nullptr;
  rt::GraphExec exec = nullptr;
  rt::Stream stream = api_graph::current_stream();

  void replay() {
    TORCH_CHECK(rt::GraphLaunch(exec, stream) == rt::kSuccess);
    api_graph::check_slots(storage);
  }

  ~TestGraph() {
    if (exec) rt::GraphExecDestroy(exec);
    if (graph) rt::GraphDestroy(graph);
  }
};

std::shared_ptr<TestGraph> Capture(
    const std::function<void()>& fn,
    api_graph::Weights weights = api_graph::make_weights()) {
  auto result = std::make_shared<TestGraph>();
  result->storage = api_graph::warmup(plan, std::move(weights), fn);
  TORCH_CHECK(rt::StreamBeginCapture(
                  result->stream,
                  rt::StreamCaptureMode::kStreamCaptureModeThreadLocal) ==
              rt::kSuccess);
  auto cleanup = c10::make_scope_exit(
      [&] { rt::StreamEndCapture(result->stream, &result->graph); });
  api_graph::record(result->storage, fn);
  cleanup.release();
  TORCH_CHECK(rt::StreamEndCapture(result->stream, &result->graph) ==
              rt::kSuccess);
  api_graph::finish_capture(result->storage);
  TORCH_CHECK(rt::GraphInstantiate(&result->exec, result->graph) ==
              rt::kSuccess);
  return result;
}
}  // namespace

PYBIND11_MODULE(_test_310p, m) {
  m.def("decode_linear", &ops::DecodeLinear);
  m.def("joint_mla_projection", &ops::JointProjection);
  m.def("decode_add_rms_norm", &ops::DecodeAddRmsNorm);
  m.def("compressed_mla_decode", &ops::CompressedMlaDecode);
  m.def("linear_graph", [](T x, T w, T y, const std::string& path) {
    namespace api = infini::ops;
    namespace graph = api::ascend::graph;
    const api::Device device(api::Device::Type::kAscend, 0);
    auto view = [&](const T& t) {
      TORCH_CHECK(t.is_contiguous() && t.scalar_type() == at::kHalf &&
                  t.device() == at::Device(at::kPrivateUse1, 0));
      return api::Tensor(t.data_ptr(),
                         api::Tensor::Shape(t.sizes().begin(), t.sizes().end()),
                         api::DataType::kFloat16, device);
    };
    auto weights = graph::make_weights();
    graph::Value parameter;
    if (!path.empty()) {
      auto file = graph::map_bytes(path, w.numel() * w.element_size());
      auto dense = graph::half_view(file, 0, {w.size(0), w.size(1)});
      parameter = graph::upload_weight(weights, dense);
    }
    auto weight = parameter ? graph::view(parameter) : view(w);
    return Capture(
        [&] {
          api::Handle handle;
          handle.set_stream(graph::current_stream());
          api::Linear::Call(
              handle, api::Linear::DefaultConfig(api::Device::Type::kAscend),
              view(x), weight, std::optional<api::Tensor>{}, view(y));
        },
        weights);
  });
  m.def("plan", [](int mode) {
    plan = static_cast<api_graph::Plan>(mode);
    ops::configure_decode(static_cast<ops::DecodePlan>(mode));
  });
  m.def("project", &ops::gemm);
  m.def("joint", &ops::project_joint);
  m.def("residual", [](T x, T r, T w) {
    T y = ops::residual_rms(x, r, w);
    return std::make_pair(y, r);
  });
  auto compressed = [](T q, T lat, T pe, T cache, T index, T phase, T wk, T wv,
                       T sine, T mask, bool record) {
    ops::Step step{};
    step.b = 16;
    step.t = 1;
    step.ix = index;
    step.c = phase.narrow(2, 0, 16);
    if (phase.size(2) >= 32) step.s = phase.narrow(2, 16, 16);
    if (sine.defined()) step.s = sine;
    step.mask = mask;
    ops::Cache kv{cache, {}};
    T out;
    auto run = [&] {
      out = ops::mla_attention(q, lat, pe, {}, wk, wv, kv, step);
      // Reset the index so the next replay can verify error recovery.
      if (record) index.zero_();
    };
    std::shared_ptr<TestGraph> graph;
    if (record)
      graph = Capture(run);
    else
      run();
    return std::make_pair(out, graph);
  };
  pybind11::class_<TestGraph, std::shared_ptr<TestGraph>>(m, "Graph")
      .def("replay", &TestGraph::replay);
  m.def("compressed",
        [compressed](T q, T lat, T pe, T cache, T index, T phase, T wk, T wv) {
          return compressed(q, lat, pe, cache, index, phase, wk, wv, {},
                            at::zeros({16, 1, 1, 256}, q.options()), false)
              .first;
        });
  m.def("compressed_custom", compressed);
  m.def("capture_weights", [](T x, T w) {
    std::vector<T> results;
    auto graph = Capture([&] {
      results.push_back(ops::gemm(x.narrow(0, 0, 1), w));
      results.push_back(ops::gemm(x, w));
    });
    graph->replay();
    ops::sync_rank();
    return results;
  });
  m.def("paged_bad",
        [](T q, T lat, T pe, T index, T phase, T wkv, int overlap) {
          ops::Step step{};
          step.b = 1;
          step.t = 1;
          step.slots = index;
          step.c = phase.narrow(2, 0, 16);
          if (phase.size(2) >= 32) step.s = phase.narrow(2, 16, 16);
          auto kv = ops::paged_cache(overlap == 2 ? 2 : 1);
          if (overlap) {
            kv.value = kv.key.narrow(0, overlap - 1, 3);
            kv.key = kv.key.narrow(0, 0, 3);
          }
          return ops::mla_attention(q, lat, pe, wkv, {}, {}, kv, step);
        });
}
