#ifndef INFINI_OPS_MOORE_SPARSE_ATTENTION_INDICES_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_SPARSE_ATTENTION_INDICES_INFINILM_KERNEL_H_

#include <musa_runtime.h>

#include "base/sparse_attention_indices_infinilm.h"

namespace infini::ops {
namespace moore_sparse_attention_indices_detail {
static __device__ int32_t Index(const int32_t* compressed, size_t t, size_t j,
                                size_t tokens, size_t selected, int64_t start,
                                int64_t window, int64_t ratio,
                                int64_t raw_offset, int64_t extra_offset,
                                int64_t raw_capacity) {
  const int64_t pos = start + t;
  const bool chunk = start && tokens > 1;
  const int64_t history = start < window - 1 ? start : window - 1;
  const int64_t compressed_base =
      chunk ? history + tokens : (start ? window : tokens);
  if (j < window) {
    const auto raw = (pos >= window - 1 ? pos - window + 1 : 0) + j;
    if (raw <= pos)
      return (raw_capacity ? raw % raw_capacity
                           : (chunk ? raw - (start - history)
                                    : (start ? raw % window : raw))) +
             raw_offset;
  } else if (ratio) {
    const auto k = j - window;
    const int64_t logical =
        ratio == 4 ? (k < selected ? (compressed ? compressed[t * selected + k]
                                                 : static_cast<int64_t>(k))
                                   : -1)
                   : static_cast<int64_t>(k);
    if (logical >= 0 && logical < (pos + 1) / ratio)
      return logical + compressed_base + extra_offset;
  }
  return -1;
}

__global__ void Build(const int32_t* compressed, int32_t* out, size_t tokens,
                      size_t width, size_t selected, int64_t start,
                      int64_t window, int64_t ratio, int64_t raw_offset,
                      int64_t extra_offset, int64_t raw_capacity) {
  const size_t t = blockIdx.x;
  for (size_t j = threadIdx.x; j < width; j += blockDim.x) {
    out[t * width + j] =
        Index(compressed, t, j, tokens, selected, start, window, ratio,
              raw_offset, extra_offset, raw_capacity);
  }
}

__global__ void BuildSlots(const int32_t* compressed, const int32_t* starts,
                           const int32_t* slots, int64_t window, int64_t ratio,
                           int64_t raw_capacity, int64_t compressed_stride,
                           size_t tokens, size_t selected, size_t extra_width,
                           int32_t* raw, int32_t* extra, int32_t* raw_lengths,
                           int32_t* extra_lengths, int64_t* write_slots) {
  const size_t row = blockIdx.x, batch = row / tokens, t = row % tokens;
  const int64_t position = starts[batch] + t, slot = slots[batch];
  for (size_t j = threadIdx.x; j < window; j += blockDim.x) {
    const auto logical = max(int64_t{0}, position - window + 1) + j;
    raw[row * window + j] = slot >= 0 && logical <= position
                                ? slot * raw_capacity + logical % raw_capacity
                                : -1;
  }
  const int64_t count = ratio ? (position + 1) / ratio : 0;
  for (size_t j = threadIdx.x; j < extra_width; j += blockDim.x) {
    const int64_t logical =
        ratio == 4 && selected
            ? (j < selected ? compressed[row * selected + j] : -1)
            : static_cast<int64_t>(j);
    extra[row * extra_width + j] = slot >= 0 && logical >= 0 && logical < count
                                       ? slot * compressed_stride + logical
                                       : -1;
  }
  if (!threadIdx.x) {
    raw_lengths[row] = slot < 0 ? 0 : min(position + 1, window);
    extra_lengths[row] =
        slot < 0 ? 0 : min(count, static_cast<int64_t>(extra_width));
    write_slots[row] =
        slot < 0 ? -1 : slot * raw_capacity + position % raw_capacity;
  }
}
struct Request {
  const int32_t* compressed;
  int32_t *raw, *extra, *raw_lengths, *extra_lengths;
  size_t tokens, selected, extra_width;
  int64_t start, raw_offset, extra_offset, raw_capacity;
};
struct Requests {
  Request items[32];
};
static __global__ void BuildMany(Requests requests, int64_t window,
                                 int64_t ratio) {
  const auto r = requests.items[blockIdx.y];
  const size_t t = blockIdx.x;
  if (t >= r.tokens) return;
  for (size_t j = threadIdx.x; j < window + r.extra_width; j += blockDim.x) {
    const auto index =
        Index(r.compressed, t, j, r.tokens, r.selected, r.start, window, ratio,
              r.raw_offset, r.extra_offset, r.raw_capacity);
    if (j < window)
      r.raw[t * window + j] = index;
    else
      r.extra[t * r.extra_width + j - window] = index;
  }
  if (!threadIdx.x) {
    r.raw_lengths[t] = min(r.start + static_cast<int64_t>(r.tokens), window);
    if (r.extra_lengths)
      r.extra_lengths[t] =
          ratio == 4 ? r.selected : (r.start + r.tokens) / ratio;
  }
}
}  // namespace moore_sparse_attention_indices_detail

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
            extra.size(2), static_cast<int32_t*>(raw.data()),
            static_cast<int32_t*>(extra.data()),
            static_cast<int32_t*>(lengths.data()),
            static_cast<int32_t*>(compressed_lengths.data()),
            static_cast<int64_t*>(write_slots.data()));
    const auto status = musaGetLastError();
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
    const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};
}  // namespace infini::ops
#endif
