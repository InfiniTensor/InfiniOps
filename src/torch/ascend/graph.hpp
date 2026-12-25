#pragma once

#include <tensor.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace infini::ops::ascend310p {
struct WeightCache;
}
namespace infini::ops::ascend::graph {
// Bound to one immutable model on the calling rank. Never share across reloads.
using Weights = std::shared_ptr<ascend310p::WeightCache>;
Weights make_weights();

// Graph buffers own backend storage, including packed layouts that cannot be
// expressed as dense views. The calling rank must keep the bindings alive.
struct Buffer;
struct Cache;
struct Positions;
struct CaptureStorage;
using Value = std::shared_ptr<Buffer>;
using KV = std::shared_ptr<Cache>;
using Step = std::shared_ptr<Positions>;
using Storage = std::shared_ptr<CaptureStorage>;

class InferenceScope {
 public:
  InferenceScope();
  ~InferenceScope();
  InferenceScope(const InferenceScope&) = delete;
  InferenceScope& operator=(const InferenceScope&) = delete;

 private:
  struct State;
  std::unique_ptr<State> state_;
};

enum class Plan { Standard, SmallBatch, LargeBatch };
void begin_rank();
void sync_rank();
// The caller captures and launches the graph on the current stream.
// Keep storage alive until the last executable referencing it is destroyed.
// One synchronous forward, with no capture or graph allocator lease.
void execute(Plan mode, Weights weights, const std::function<void()>& fn);
Storage warmup(Plan mode, Weights weights, const std::function<void()>& fn);
void record(const Storage& storage, const std::function<void()>& fn);
void finish_capture(const Storage& storage);
void check_slots(const Storage& storage);

Value map_bytes(const std::string& path, int64_t size);
Value half_view(Value bytes, int64_t offset, std::vector<int64_t> shape);
Value upload(Value input);
// Own an immutable parameter for the lifetime of this model's packed layouts.
Value upload_weight(const Weights& weights, Value input);
Tensor view(const Value& value);
Value empty_matrix(int64_t rows, int64_t columns);
Value columns(Value matrix, int64_t start, int64_t length);
void* current_stream();
Value concat_rows(Value a, Value b);
Value head_projection(Value weight, int heads, bool transpose);
Value rotary_table(int length, double base, const std::vector<float>& factors);
Value causal_mask(int length, double fill);
Value make_flash_mask(Value mask);
Value indices(int rows, int columns);
Value input_ids(int batch, int length);
// Two non-overlapping views on an int32 [2,B] upload.
Value input_row(Value storage, int row, bool column);
Value lengths(int batch, int length, bool device);
void copy_input(Value destination, const int32_t* source);
// Borrowed dense FP16 data. A new replay overwrites the same storage.
void* half_data(Value matrix, int rows, int columns);

KV paged_cache(int batch);
KV compressed_cache(int batch, int capacity, int width);
Step position_inputs(int batch, int length, Value position, Value table,
                     Value causal, Value slots, Value blocks, Value lengths,
                     Value flash, Value split);
Value reshape(Value input, const std::vector<int64_t>& shape);
Value mla_attention(Value q, Value latent, Value pe, Value wkv, Value wk,
                    Value wv, KV cache, Step positions);

}  // namespace infini::ops::ascend::graph
