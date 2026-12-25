#include "graph.hpp"
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGraph.h>

#include <c10/core/InferenceMode.h>
#include <c10/util/ScopeExit.h>

#include <algorithm>
#include <utility>

#include "data_type.h"
#include "decode_context.hpp"

namespace infini::ops::ascend::graph {
namespace backend = ::infini::ops::ascend310p;
struct Buffer {
  at::Tensor tensor;
  at::Tensor staging{};
};
struct Cache {
  backend::Cache cache;
};
struct Positions {
  backend::Step step;
};
struct InferenceScope::State {
  c10::InferenceMode mode;
};
InferenceScope::InferenceScope() : state_(std::make_unique<State>()) {}
InferenceScope::~InferenceScope() = default;

namespace {
Value wrap(at::Tensor tensor) {
  return std::make_shared<Buffer>(Buffer{std::move(tensor)});
}
const at::Tensor& get(const Value& x) {
  TORCH_CHECK(x, "missing graph buffer");
  return x->tensor;
}
at::Tensor optional(const Value& x) { return x ? get(x) : at::Tensor{}; }

}  // namespace

void begin_rank() { backend::begin_rank(); }
void sync_rank() { backend::sync_rank(); }
Value map_bytes(const std::string& path, int64_t size) {
  TORCH_CHECK(size > 0, "empty file");
  return wrap(at::from_file(path, false, size, at::kByte));
}
Value half_view(Value bytes, int64_t offset, std::vector<int64_t> shape) {
  const auto& file = get(bytes);
  TORCH_CHECK(offset >= 0 && offset % 2 == 0 && offset <= file.numel(),
              "invalid FP16 offset");
  int64_t length = 2;
  for (int64_t dim : shape) {
    TORCH_CHECK(dim > 0 && dim <= (file.numel() - offset) / length,
                "FP16 tensor exceeds mapped range");
    length *= dim;
  }
  return wrap(file.narrow(0, offset, length).view(at::kHalf).view(shape));
}
Value upload(Value input) { return wrap(backend::upload(get(input))); }
Tensor view(const Value& value) {
  const auto& t = get(value);
  TORCH_CHECK(t.device() == backend::npu && t.is_contiguous() &&
                  (t.scalar_type() == at::kHalf || t.scalar_type() == at::kInt),
              "expected contiguous FP16 or int32 on NPU");
  return Tensor(t.data_ptr(), Tensor::Shape(t.sizes().begin(), t.sizes().end()),
                t.scalar_type() == at::kHalf ? DataType::kFloat16 : DataType::kInt32,
                Device(Device::Type::kAscend, 0));
}
Value reshape(Value input, const std::vector<int64_t>& shape) {
  return wrap(get(input).view(shape));
}
Value empty_matrix(int64_t rows, int64_t columns) {
  return wrap(at::empty({rows, columns}, at::device(backend::npu).dtype(at::kHalf)));
}
Value columns(Value matrix, int64_t start, int64_t length) {
  return wrap(get(matrix).narrow(1, start, length).contiguous());
}
void* current_stream() { return c10_npu::getCurrentNPUStream().stream(); }
Value concat_rows(Value a, Value b) {
  return wrap(at::cat({get(a), get(b)}));
}
Value head_projection(Value weight, int heads, bool transpose) {
  const auto& w = get(weight);
  TORCH_CHECK(w.dim() == 2 && heads > 0 && w.size(0) % (2LL * heads) == 0,
              "invalid head projection");
  auto parts = w.view({heads, -1, w.size(1)}).chunk(2, 1);
  auto result = transpose ? parts[1].transpose(1, 2) : parts[0];
  return wrap(backend::upload(result.contiguous()));
}
Value rotary_table(int length, double base, const std::vector<float>& factors) {
  auto freq = at::pow(base, -at::arange(factors.size(), at::kFloat) /
                                static_cast<double>(factors.size())) /
              at::tensor(factors, at::kFloat);
  auto phase = at::outer(at::arange(length, at::kFloat), freq);
  return wrap(backend::upload(at::cat({phase.cos(), phase.sin()}, 1)));
}
Value causal_mask(int length, double fill) {
  return wrap(backend::upload(
      at::full({length, length}, fill, at::kHalf).triu(1)));
}
Value make_flash_mask(Value mask) {
  auto tiles = get(mask).view({1, 2048, 128, 16}).transpose(1, 2).contiguous();
  return wrap(at_npu::native::custom_ops::npu_format_cast(tiles, 29));
}
Value indices(int rows, int columns) {
  return wrap(backend::upload(
      at::arange(int64_t{rows} * columns, at::kInt).view({rows, columns})));
}
Value input_ids(int batch, int length) {
  auto dst = wrap(backend::zeros({batch, length}, at::kInt));
  dst->staging = at::empty({batch, length}, at::device(at::kCPU)
                                                .dtype(at::kInt)
                                                .pinned_memory(true));
  return dst;
}
Value input_row(Value storage, int row, bool column) {
  const auto& t = get(storage);
  TORCH_CHECK(t.dim() == 2 && t.size(0) == 2 && t.size(1) > 0 &&
                  t.scalar_type() == at::kInt && t.is_contiguous() &&
                  row >= 0 && row < 2,
              "invalid input row");
  auto view = t.select(0, row);
  return wrap(column ? view.unsqueeze(1) : view);
}
Value lengths(int batch, int length, bool device) {
  auto x = at::full({batch}, length, at::kInt);
  return wrap(device ? backend::upload(x) : x);
}
void copy_input(Value destination, const int32_t* source) {
  TORCH_CHECK(source, "missing token IDs");
  const auto& dst = get(destination);
  if (!destination->staging.defined()) {
    dst.copy_(at::from_blob(const_cast<int32_t*>(source), dst.sizes(), at::kInt));
    return;
  }
  // A single rank binds its next batch only after replay has completed.
  auto& host = destination->staging;
  std::copy_n(source, host.numel(), host.data_ptr<int32_t>());
  dst.copy_(host, true);
}
void* half_data(Value matrix, int rows, int columns) {
  const auto& t = get(matrix);
  backend::CheckTensor(t, at::kHalf, {rows, columns}, "graph matrix");
  return t.data_ptr();
}

KV paged_cache(int batch) {
  return std::make_shared<Cache>(Cache{backend::paged_cache(batch)});
}
KV compressed_cache(int batch, int capacity, int width) {
  return std::make_shared<Cache>(
      Cache{{backend::zeros({batch, capacity, width}, at::kHalf), {}}});
}
Step position_inputs(int b, int t, Value ix, Value table, Value causal,
                     Value slots, Value blocks, Value lengths, Value flash,
                     Value split) {
  auto result = std::make_shared<Positions>();
  auto& step = result->step;
  step.b = b;
  step.t = t;
  step.prefill = t == 128;
  step.ix = get(ix);
  step.blocks = get(blocks);
  step.qlens = get(lengths);
  step.flash_mask = get(step.prefill ? flash : split);
  at::Tensor pos;
  if (step.prefill) {
    pos = get(table).narrow(0, 0, t).repeat({b, 1});
    step.slots = get(slots).narrow(1, 0, t).contiguous().flatten();
  } else {
    auto steps = step.ix.unsqueeze(1) + get(slots)[0].narrow(0, 0, t);
    pos = get(table).index_select(0, steps.flatten());
    step.mask = get(causal).index_select(0, steps.flatten()).view({b, t, 1, -1});
    step.slots = (steps + get(slots).narrow(1, 0, 1)).flatten();
    step.lens = step.ix + t;
  }
  auto cs = pos.view({b * t, 1, -1}).chunk(2, -1);
  step.c = cs[0];
  step.s = cs[1];
  return result;
}
Value mla_attention(Value q, Value lat, Value pe, Value wkv, Value wk,
                    Value wv, KV cache, Step positions) {
  TORCH_CHECK(cache && positions, "missing attention state");
  return wrap(backend::mla_attention(get(q), get(lat), get(pe), optional(wkv),
                                     optional(wk), optional(wv), cache->cache,
                                     positions->step));
}
}  // namespace infini::ops::ascend::graph
