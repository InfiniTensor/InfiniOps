#include <c10/util/ScopeExit.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGraph.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>

#include <algorithm>
#include <map>
#include <tuple>

#include "data_type.h"
#include "torch/ascend/decode_context.hpp"
#include "torch/ascend/graph.hpp"

namespace infini::ops::ascend310p {
namespace op = at_npu::native::custom_ops;
thread_local DecodePlan plan = Standard;
namespace {
using PackKey =
    std::tuple<const void *, int64_t, int64_t, int64_t, int, int, int64_t>;
struct PackedWeight {
  T source;  // Keep the storage alive until the graph is destroyed.
  T tiles;
};

}  // namespace
struct WeightCache {
  using Key = std::tuple<const void*, int64_t, int64_t>;
  std::map<Key, ascend::graph::Value> parameters;
  std::map<PackKey, PackedWeight> entries;
};
namespace {
void CheckSlots(const T &flags) {
  if (flags.defined()) {
    TORCH_CHECK(!flags.cpu().any().item<bool>(),
                "MLA slot outside request cache");
  }
}

struct Resources {
  std::shared_ptr<WeightCache> weights;
  T slot_errors;
};

// All passes of one immutable model may reuse the same packed weights.
// Unregistered parameters are never eligible for the packed Linear path.
thread_local Resources *building = nullptr;
struct BuildScope {
  explicit BuildScope(Resources *graph) {
    TORCH_CHECK(!building, "nested execution is unsupported");
    building = graph;
  }
  ~BuildScope() { building = nullptr; }
};

}  // namespace

// SDPA also uses this scope for its compressed cache implementation.
bool BuildingGraph() { return building != nullptr; }

bool IsModelWeight(const void* data, int64_t rows, int64_t columns) {
  return building && building->weights->parameters.count({data, rows, columns});
}

T PreparedNz(T w) {
  TORCH_CHECK(building, "weight packing requires a graph owner");
  const PackKey key{w.data_ptr(), 0, w.size(0), w.size(1), 0, 0, -1};
  auto it = building->weights->entries.find(key);
  if (it != building->weights->entries.end()) return it->second.tiles;
  auto nz = op::npu_format_cast(w, 29);
  building->weights->entries.emplace(key, PackedWeight{w, nz});
  return nz;
}

T SlotErrors() {
  return building ? building->slot_errors : zeros({8, 8}, at::kInt);
}

void FinishSlots(const T &flags) {
  if (!building) CheckSlots(flags);
}

T PackTiles(T w, int64_t batch, int64_t n, int64_t k, int nt, int kt) {
  const PackKey key{w.data_ptr(),
                    batch,
                    w.size(0),
                    k,
                    nt,
                    kt,
                    w.is_inference() ? -1 : w._version()};
  if (building) {
    auto it = building->weights->entries.find(key);
    if (it != building->weights->entries.end()) return it->second.tiles;
  }
  auto cpu = op::npu_format_cast(w, 2).cpu();
  if (n != w.size(0))
    cpu = at::constant_pad_nd(cpu, {0, 0, 0, n - w.size(0)}, 0);
  auto tiles = upload(cpu.view({n / nt, nt / 16, 16, k / kt, kt / 16, 16})
                          .permute({0, 3, 4, 1, 2, 5})
                          .contiguous());
  if (building) building->weights->entries.emplace(key, PackedWeight{w, tiles});
  return tiles;
}
void configure_decode(DecodePlan mode) { plan = mode; }
void begin_rank() {
  c10_npu::setCurrentNPUStream(c10_npu::getNPUStreamFromPool(0));
}
void sync_rank() { c10_npu::getCurrentNPUStream().synchronize(); }

}  // namespace infini::ops::ascend310p

namespace infini::ops::ascend::graph {
Weights make_weights() { return std::make_shared<ascend310p::WeightCache>(); }

Value upload_weight(const Weights& weights, Value input) {
  TORCH_CHECK(weights, "missing parameter owner");
  auto value = upload(std::move(input));
  const auto tensor = view(value);
  TORCH_CHECK(tensor.dtype() == DataType::kFloat16 &&
                  (tensor.ndim() == 1 || tensor.ndim() == 2),
              "expected FP16 vector or matrix parameter");
  weights->parameters.emplace(
      ascend310p::WeightCache::Key{tensor.data(), tensor.size(0),
                                tensor.ndim() == 1 ? 0 : tensor.size(1)},
      value);
  return value;
}
}  // namespace infini::ops::ascend::graph

namespace infini::ops::ascend::graph {
namespace backend = ::infini::ops::ascend310p;
namespace allocator = c10_npu::NPUCachingAllocator;

struct CaptureStorage {
  backend::Resources buffers;
  backend::DecodePlan mode;
  aclrtStream stream;
  decltype(c10_npu::graph_pool_handle()) pool{};
  bool allocated = false;
  bool active = false;
  void end() {
    if (!active) return;
    active = false;
    allocator::endAllocateToPool(0, pool);
  }

  ~CaptureStorage() {
    end();
    if (allocated) allocator::releasePool(0, pool);
  }
};

namespace {
void emit(CaptureStorage& storage, const std::function<void()>& fn) {
  TORCH_CHECK(current_stream() == storage.stream, "capture stream changed");
  backend::BuildScope scope(&storage.buffers);
  const auto previous = backend::plan;
  auto restore = c10::make_scope_exit(
      [previous] { backend::configure_decode(previous); });
  backend::configure_decode(storage.mode);
  if (storage.buffers.slot_errors.defined()) storage.buffers.slot_errors.zero_();
  fn();
}
}  // namespace

static Storage run_once(Plan mode, Weights weights, const std::function<void()>& fn) {
  auto storage = std::make_shared<CaptureStorage>();
  storage->stream = current_stream();
  storage->mode = mode == Plan::SmallBatch ? backend::SmallBatch
                  : mode == Plan::LargeBatch ? backend::LargeBatch
                                            : backend::Standard;
  storage->buffers.weights = std::move(weights);
  TORCH_CHECK(storage->buffers.weights, "missing immutable weights");
  if (mode != Plan::Standard)
    storage->buffers.slot_errors = backend::zeros({8, 8}, at::kInt);
  emit(*storage, fn);
  TORCH_CHECK(infini::rt::runtime::StreamSynchronize(storage->stream) ==
                  infini::rt::runtime::kSuccess,
              "failed to synchronize forward");
  check_slots(storage);
  return storage;
}

void execute(Plan mode, Weights weights, const std::function<void()>& fn) {
  run_once(mode, std::move(weights), fn);
}

Storage warmup(Plan mode, Weights weights, const std::function<void()>& fn) {
  auto storage = run_once(mode, std::move(weights), fn);
  storage->pool = c10_npu::graph_pool_handle();
  auto *ctx = storage.get();
  allocator::beginAllocateToPool(0, storage->pool, [ctx](aclrtStream s) {
    aclmdlRICaptureStatus state{}, root{};
    aclmdlRI owner = nullptr, model = nullptr;
    TORCH_CHECK(aclmdlRICaptureGetInfo(s, &state, &owner) == ACL_SUCCESS);
    TORCH_CHECK(aclmdlRICaptureGetInfo(ctx->stream, &root, &model) == ACL_SUCCESS);
    return state == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE && owner == model;
  });
  storage->allocated = storage->active = true;
  return storage;
}

void record(const Storage& storage, const std::function<void()>& fn) {
  TORCH_CHECK(storage && storage->active, "invalid storage");
  emit(*storage, fn);
}

void finish_capture(const Storage& storage) { storage->end(); }

void check_slots(const Storage& storage) {
  TORCH_CHECK(storage && current_stream() == storage->stream,
              "invalid replay stream");
  backend::CheckSlots(storage->buffers.slot_errors);
}
}  // namespace infini::ops::ascend::graph
