#include "tensor_fixture.h"

#ifdef TEST_MODERN_ONLY
#include <infini/ops/contracts/copy.h>
#include <infini/ops/contracts/reshape_and_cache_flash.h>
#endif

#include <algorithm>
#include <iostream>

using namespace cambricon_test;
using namespace infini::ops;

namespace {
struct Graph {
  ~Graph() {
    if (exec)
      (void)cnrtTaskTopoEntityDestroy(exec);
    if (definition)
      (void)cnrtTaskTopoDestroy(definition);
  }
  cnrtTaskTopo_t definition{};
  cnrtTaskTopoEntity_t exec{};
};
} // namespace

int main() {
  const char *phase = "admission";
  try {
    use_isolated_card();
    const Device device(Device::Type::kCambricon, 0);
    const auto fp32 = DataType::kFloat32;
    Buffer src(4 * sizeof(float)), key(6 * sizeof(float)), value(4 * sizeof(float));
    Buffer slots(2 * sizeof(int64_t)), kc(8 * sizeof(float)), vc(8 * sizeof(float));
    const Tensor source(src.data, {2, 1, 2}, fp32, device);
    const Tensor key_view(key.data, {2, 1, 2}, fp32, device, {3, 2, 1});
    const Tensor value_view(value.data, {2, 1, 2}, fp32, device);
    const Tensor slot_view(slots.data, {2}, DataType::kInt64, device);
    const Tensor key_cache(kc.data, {2, 2, 1, 2}, fp32, device);
    const Tensor value_cache(vc.data, {2, 2, 1, 2}, fp32, device);
    std::vector<float> blank(8, -37), key_padding(6, -99);
    const auto reset = [&] {
      kc.put(blank);
      vc.put(blank);
      key.put(key_padding);
    };
    const auto payload = [&](std::vector<float> a, std::vector<float> b, std::vector<int64_t> map) {
      src.put(a);
      value.put(b);
      slots.put(map);
    };
    const auto verify = [&](std::vector<float> want_key, std::vector<float> want_value) {
      require(kc.get<float>() == want_key && vc.get<float>() == want_value, "cache data or guards differ");
      const auto staging = key.get<float>();
      require(staging[2] == -99 && staging[5] == -99, "CNNL copy changed padding");
    };
    phase = "prepare";
#ifdef TEST_MODERN_ONLY
    Context context(device);
    Queue queue;
    context.stream = queue.value;
    const contracts::Copy::Args copy_args{source, key_view};
    const contracts::ReshapeAndCacheFlash::Args cache_args{
        key_view, value_view, slot_view, key_cache, value_cache};
    auto copy = functional::prepare_copy_args(context, copy_args, {true});
    auto cache = functional::prepare_reshape_and_cache_flash_args(context, cache_args);
    require(!copy.capture_safe() && !cache.capture_safe(), "unexpected change in capture policy");
    Buffer workspace(std::max(copy.workspace_size_in_bytes(), cache.workspace_size_in_bytes()));
    context.workspace = workspace.data;
    context.workspace_size_in_bytes = workspace.bytes;
    const auto execute = [&] {
      copy.run(context, copy_args);
      cache.run(context, cache_args);
    };
#else
    const Tensor unused(nullptr, {1}, fp32, device);
    const std::string cache_mode = "auto";
    auto copy = Copy::Make(Copy::DefaultConfig(device.type()), source, true, key_view);
    auto cache = ReshapeAndCacheFlash::Make(ReshapeAndCacheFlash::DefaultConfig(device.type()),
        key_view, value_view, slot_view, unused, unused, cache_mode, key_cache, value_cache);
    require(!copy->capture_safe() && !cache->capture_safe(), "unexpected change in production capture policy");
    Buffer workspace(std::max(copy->workspace_size_in_bytes(), cache->workspace_size_in_bytes()));
    Queue queue;
    Handle handle;
    handle.set_stream(queue.value);
    handle.set_workspace(workspace.data);
    handle.set_workspace_size_in_bytes(workspace.bytes);
    const auto execute = [&] {
      (*copy)(handle, source, true, key_view);
      (*cache)(handle, key_view, value_view, slot_view, unused, unused, cache_mode, key_cache, value_cache);
    };
#endif

    reset();
    payload({1, 2, 3, 4}, {-1, -2, -3, -4}, {1, 3});
    phase = "eager_control";
    execute();
    check(cnrtQueueSync(queue.value));
    const std::vector<float> first_k{-37, -37, 1, 2, -37, -37, 3, 4};
    const std::vector<float> first_v{-37, -37, -1, -2, -37, -37, -3, -4};
    verify(first_k, first_v);
    reset();

    Graph graph;
    phase = "begin_capture";
    check(cnrtQueueBeginCapture(queue.value, cnrtQueueCaptureModeRelaxed));
    phase = "record_prepared_cnnl_copy_then_bang_cache_write";
    try {
      execute();
    } catch (...) {
      (void)cnrtQueueEndCapture(queue.value, &graph.definition);
      throw;
    }
    phase = "end_capture";
    check(cnrtQueueEndCapture(queue.value, &graph.definition));
    require(graph.definition != nullptr, "capture returned no TaskTopo");
    phase = "instantiate";
    check(cnrtTaskTopoInstantiate(&graph.exec, graph.definition, nullptr, nullptr, 0));
    phase = "before_replay";
    verify(blank, blank);
    require(key.get<float>() == key_padding, "CNNL copy executed before graph launch");

    phase = "first_replay";
    check(cnrtTaskTopoEntityInvoke(graph.exec, queue.value));
    check(cnrtQueueSync(queue.value));
    verify(first_k, first_v);

    reset();
    payload({11, 12, 13, 14}, {21, 22, 23, 24}, {2, -1});
    phase = "second_replay";
    check(cnrtTaskTopoEntityInvoke(graph.exec, queue.value));
    check(cnrtQueueSync(queue.value));
    verify({-37, -37, -37, -37, 11, 12, -37, -37}, {-37, -37, -37, -37, 21, 22, -37, -37});
    std::cout << "MIXED_CNRT_GRAPH_TWO_REPLAYS_OK\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "GRAPH_DIAGNOSTIC_FAILED " << phase << ' ' << error.what() << '\n';
    return 1;
  }
}
