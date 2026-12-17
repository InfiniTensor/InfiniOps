#ifndef INFINI_OPS_MOORE_SPARSE_ATTENTION_INDICES_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_SPARSE_ATTENTION_INDICES_INFINILM_KERNEL_H_

#include "base/sparse_attention_indices_infinilm.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<SparseAttentionIndicesInfinilm, Device::Type::kMoore>
    : public SparseAttentionIndicesInfinilm {
 public:
  bool capture_safe() const override { return true; }

  Operator(const Tensor compressed, const Tensor starts, const Tensor slots,
           const int64_t window, const int64_t ratio,
           const int64_t raw_capacity, const int64_t compressed_stride,
           Tensor raw, Tensor extra, Tensor lengths, Tensor compressed_lengths,
           Tensor write_slots)
      : SparseAttentionIndicesInfinilm(compressed, starts, slots, window, ratio,
                                       raw_capacity, compressed_stride, raw,
                                       extra, lengths, compressed_lengths,
                                       write_slots) {}

  void operator()(const Tensor compressed, const Tensor starts,
                  const Tensor slots, const int64_t window, const int64_t ratio,
                  const int64_t raw_capacity, const int64_t compressed_stride,
                  Tensor raw, Tensor extra, Tensor lengths,
                  Tensor compressed_lengths,
                  Tensor write_slots) const override {
    if (!raw.numel()) return;
    moore_sparse_attention_indices_detail::
        BuildSlots<<<raw.size(0) * raw.size(1), 256, 0,
                     static_cast<musaStream_t>(stream_)>>>(
            static_cast<const int32_t*>(compressed.data()),
            static_cast<const int32_t*>(starts.data()),
            static_cast<const int32_t*>(slots.data()), window, ratio,
            raw_capacity, compressed_stride, raw.size(1), compressed.size(2),
            extra.size(2), compressed.stride(0), compressed.stride(1),
            static_cast<int32_t*>(raw.data()),
            static_cast<int32_t*>(extra.data()),
            static_cast<int32_t*>(lengths.data()),
            static_cast<int32_t*>(compressed_lengths.data()),
            static_cast<int64_t*>(write_slots.data()));
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }

  Operator(const std::vector<Tensor> compressed,
           const std::vector<int64_t> starts, const int64_t window,
           const int64_t ratio, const std::vector<int64_t> raw_offsets,
           const std::vector<int64_t> compressed_offsets,
           const std::vector<int64_t> raw_capacities,
           const std::vector<int64_t> consecutive_counts,
           std::vector<Tensor> raw_indices, std::vector<Tensor> extra_indices,
           std::vector<Tensor> raw_lengths, std::vector<Tensor> extra_lengths)
      : SparseAttentionIndicesInfinilm(
            compressed, starts, window, ratio, raw_offsets, compressed_offsets,
            raw_capacities, consecutive_counts, raw_indices, extra_indices,
            raw_lengths, extra_lengths) {}
  static bool supports(const Tensor compressed, const int64_t, const int64_t,
                       const int64_t, std::optional<int64_t>,
                       std::optional<int64_t>, std::optional<int64_t>,
                       std::optional<int64_t>, const Tensor out) {
    return out.dtype() == DataType::kInt32 && out.IsContiguous() &&
           (!compressed.numel() || compressed.IsContiguous());
  }

  Operator(const Tensor compressed, const int64_t start_pos,
           const int64_t window, const int64_t ratio,
           std::optional<int64_t> raw_offset,
           std::optional<int64_t> compressed_offset,
           std::optional<int64_t> raw_capacity,
           std::optional<int64_t> consecutive_count, Tensor out)
      : SparseAttentionIndicesInfinilm(compressed, start_pos, window, ratio,
                                       raw_offset, compressed_offset,
                                       raw_capacity, consecutive_count, out) {
    assert(supports(compressed, start_pos, window, ratio, raw_offset,
                    compressed_offset, raw_capacity, consecutive_count, out));
  }

  void operator()(const Tensor compressed, const int64_t start_pos,
                  const int64_t window, const int64_t ratio,
                  std::optional<int64_t> raw_offset,
                  std::optional<int64_t> compressed_offset,
                  std::optional<int64_t> raw_capacity,
                  std::optional<int64_t> consecutive_count,
                  Tensor out) const override {
    if (!out.size(0)) return;
    moore_sparse_attention_indices_detail::
        Build<<<out.size(0), 256, 0, static_cast<musaStream_t>(stream_)>>>(
            consecutive_count ? nullptr
                              : static_cast<const int32_t*>(compressed.data()),
            static_cast<int32_t*>(out.data()), out.size(0), out.size(2),
            consecutive_count.value_or(compressed.size(1)), start_pos, window,
            ratio, raw_offset.value_or(0), compressed_offset.value_or(0),
            raw_capacity.value_or(0));
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess &&
           "Moore SparseAttentionIndicesInfinilm launch failed.");
  }

  void operator()(const std::vector<Tensor> compressed,
                  const std::vector<int64_t> starts, const int64_t window,
                  const int64_t ratio, const std::vector<int64_t> raw_offsets,
                  const std::vector<int64_t> compressed_offsets,
                  const std::vector<int64_t> raw_capacities,
                  const std::vector<int64_t> consecutive_counts,
                  std::vector<Tensor> raw_indices,
                  std::vector<Tensor> extra_indices,
                  std::vector<Tensor> raw_lengths,
                  std::vector<Tensor> extra_lengths) const override {
    for (size_t begin = 0; begin < compressed.size(); begin += 32) {
      moore_sparse_attention_indices_detail::Requests requests{};
      const auto count = std::min<size_t>(32, compressed.size() - begin);
      size_t tokens = 0;
      for (size_t i = 0; i < count; ++i) {
        const auto j = begin + i;
        requests.items[i] = {
            consecutive_counts[j] >= 0
                ? nullptr
                : static_cast<const int32_t*>(compressed[j].data()),
            static_cast<int32_t*>(raw_indices[j].data()),
            extra_indices.empty()
                ? nullptr
                : static_cast<int32_t*>(extra_indices[j].data()),
            static_cast<int32_t*>(raw_lengths[j].data()),
            extra_lengths.empty()
                ? nullptr
                : static_cast<int32_t*>(extra_lengths[j].data()),
            compressed[j].size(0),
            static_cast<size_t>(consecutive_counts[j] >= 0
                                    ? consecutive_counts[j]
                                    : compressed[j].size(1)),
            extra_indices.empty() ? 0 : extra_indices[j].size(2),
            starts[j],
            raw_offsets[j],
            compressed_offsets[j],
            raw_capacities[j]};
        tokens = std::max(tokens, compressed[j].size(0));
      }
      if (tokens)
        moore_sparse_attention_indices_detail::BuildMany<<<
            dim3(tokens, count), 256, 0, static_cast<musaStream_t>(stream_)>>>(
            requests, window, ratio);
    }
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};

}  // namespace infini::ops

#endif
