#ifndef INFINI_OPS_BASE_SPARSE_ATTENTION_INDICES_INFINILM_H_
#define INFINI_OPS_BASE_SPARSE_ATTENTION_INDICES_INFINILM_H_

#include <cassert>
#include <optional>

#include "operator.h"

namespace infini::ops {

// Single-request prefill, continuation chunk or decode. `raw_capacity` selects
// ring addressing independently of the visible window; otherwise multi-token
// continuations use chronological history + current rows.
// Combine C4 top-k / completed C128 groups and pad to FlashMLA's 64.
// Offsets address shared KV pages while retaining invalid indices as -1.
// A consecutive count selects [0, count) instead of explicit compressed rows;
// -1 in the batch form retains explicit selection.
// In the device-slot form, negative slots produce empty attention and no write.
class SparseAttentionIndicesInfinilm
    : public Operator<SparseAttentionIndicesInfinilm> {
 public:
  SparseAttentionIndicesInfinilm(const Tensor compressed,
                                 const int64_t start_pos, const int64_t window,
                                 const int64_t ratio,
                                 std::optional<int64_t> raw_offset,
                                 std::optional<int64_t> compressed_offset,
                                 std::optional<int64_t> raw_capacity,
                                 std::optional<int64_t> consecutive_count,
                                 Tensor out) {
    assert(start_pos >= 0 && window > 0);
    assert(ratio == 0 || ratio == 4 || ratio == 128);
    assert(out.ndim() == 3 && out.size(1) == 1 && out.size(2) % 64 == 0);
    assert(compressed.ndim() == 2 && compressed.size(0) == out.size(0));
    assert(compressed.dtype() == DataType::kInt32 &&
           compressed.device() == out.device());
    assert(ratio == 4 || compressed.size(1) == 0);
    const auto count = ratio == 4
                           ? consecutive_count.value_or(compressed.size(1))
                       : ratio == 128 ? (start_pos + out.size(0)) / 128
                                      : 0;
    assert(out.size(2) >= window + count);
  }
  // Independent requests write raw/compressed indices and lengths directly
  // into their final attention buffers.
  SparseAttentionIndicesInfinilm(const std::vector<Tensor> compressed_rows,
                                 const std::vector<int64_t> starts,
                                 const int64_t window, const int64_t ratio,
                                 const std::vector<int64_t> raw_offsets,
                                 const std::vector<int64_t> compressed_offsets,
                                 const std::vector<int64_t> raw_capacities,
                                 const std::vector<int64_t> consecutive_counts,
                                 std::vector<Tensor> raw_indices,
                                 std::vector<Tensor> extra_indices,
                                 std::vector<Tensor> raw_lengths,
                                 std::vector<Tensor> extra_lengths) {
    const auto count = compressed_rows.size();
    assert(starts.size() == count && raw_offsets.size() == count);
    assert(consecutive_counts.size() == count);
    assert(compressed_offsets.size() == count &&
           raw_capacities.size() == count);
    assert(raw_indices.size() == count && raw_lengths.size() == count);
    assert(extra_indices.empty() || extra_indices.size() == count);
    assert(extra_lengths.size() == extra_indices.size());
    assert(window > 0 && (ratio == 0 || ratio == 4 || ratio == 128));
    for (size_t i = 0; i < count; ++i) {
      const auto tokens = compressed_rows[i].size(0);
      assert(compressed_rows[i].ndim() == 2 && starts[i] >= 0);
      assert(ratio == 4 || compressed_rows[i].size(1) == 0);
      assert((raw_indices[i].shape() ==
              Tensor::Shape{tokens, 1, static_cast<size_t>(window)}));
      assert(raw_lengths[i].shape() == Tensor::Shape{tokens});
      for (const auto t : {compressed_rows[i], raw_indices[i], raw_lengths[i]})
        assert(t.dtype() == DataType::kInt32 && t.IsContiguous() &&
               t.device() == compressed_rows.front().device());
      if (!extra_indices.empty()) {
        assert(ratio != 0 && extra_indices[i].ndim() == 3);
        assert(extra_indices[i].size(0) == tokens &&
               extra_indices[i].size(1) == 1);
        assert(extra_lengths[i].shape() == Tensor::Shape{tokens});
        const auto selected = ratio == 4 ? (consecutive_counts[i] >= 0
                                                ? consecutive_counts[i]
                                                : compressed_rows[i].size(1))
                                         : (starts[i] + tokens) / ratio;
        assert(extra_indices[i].size(2) >= selected);
        for (const auto t : {extra_indices[i], extra_lengths[i]})
          assert(t.dtype() == DataType::kInt32 && t.IsContiguous() &&
                 t.device() == compressed_rows.front().device());
      }
    }
  }

  virtual void operator()(const Tensor compressed, const int64_t start_pos,
                          const int64_t window, const int64_t ratio,
                          std::optional<int64_t> raw_offset,
                          std::optional<int64_t> compressed_offset,
                          std::optional<int64_t> raw_capacity,
                          std::optional<int64_t> consecutive_count,
                          Tensor out) const = 0;

  virtual void operator()(const std::vector<Tensor> compressed_rows,
                          const std::vector<int64_t> starts,
                          const int64_t window, const int64_t ratio,
                          const std::vector<int64_t> raw_offsets,
                          const std::vector<int64_t> compressed_offsets,
                          const std::vector<int64_t> raw_capacities,
                          const std::vector<int64_t> consecutive_counts,
                          std::vector<Tensor> raw_indices,
                          std::vector<Tensor> extra_indices,
                          std::vector<Tensor> raw_lengths,
                          std::vector<Tensor> extra_lengths) const = 0;

  // Rectangular decode with device request positions and physical cache slots.
  SparseAttentionIndicesInfinilm(
      const Tensor compressed, const Tensor starts, const Tensor slots,
      const int64_t window, const int64_t ratio, const int64_t raw_capacity,
      const int64_t compressed_stride, Tensor raw, Tensor extra, Tensor lengths,
      Tensor compressed_lengths, Tensor write_slots) {
    assert(compressed.ndim() == 3 && raw.ndim() == 3 && extra.ndim() == 3);
    assert(window > 0 && raw_capacity >= window &&
           (ratio == 0 || ratio == 4 || ratio == 128));
    assert(raw.size(0) == compressed.size(0) &&
           raw.size(1) == compressed.size(1));
    assert(raw.size(2) == static_cast<size_t>(window));
    assert(extra.size(0) == raw.size(0) && extra.size(1) == raw.size(1));
    for (auto t : {starts, slots}) {
      assert(t.shape() == Tensor::Shape{raw.size(0)});
      assert(t.dtype() == DataType::kInt32 && t.IsContiguous() &&
             t.device() == raw.device());
    }
    for (auto t : {lengths, compressed_lengths, write_slots}) {
      assert(t.shape() == Tensor::Shape{raw.size(0) * raw.size(1)});
      assert(t.IsContiguous() && t.device() == raw.device());
    }
    assert(lengths.dtype() == DataType::kInt32 &&
           compressed_lengths.dtype() == DataType::kInt32);
    assert(write_slots.dtype() == DataType::kInt64);
    assert(compressed.dtype() == DataType::kInt32 &&
           compressed.device() == raw.device() &&
           (!compressed.numel() || compressed.stride(2) == 1));
    for (auto t : {raw, extra})
      assert(t.dtype() == DataType::kInt32 && t.IsContiguous() &&
             t.device() == raw.device());
  }

  virtual void operator()(const Tensor compressed, const Tensor starts,
                          const Tensor slots, const int64_t window,
                          const int64_t ratio, const int64_t raw_capacity,
                          const int64_t compressed_stride, Tensor raw,
                          Tensor extra, Tensor lengths,
                          Tensor compressed_lengths,
                          Tensor write_slots) const = 0;
};

}  // namespace infini::ops

#endif
