#include "kernel.cuh"

namespace infini::ops::moore_sparse_attention_indices_detail {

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

static __device__ int64_t RingIndex(int64_t pos, int64_t capacity) {
  return (capacity & (capacity - 1)) == 0 ? pos & (capacity - 1)
                                          : pos % capacity;
}

__global__ void BuildSlots(const int32_t* compressed, const int32_t* starts,
                           const int32_t* slots, int64_t window, int64_t ratio,
                           int64_t raw_capacity, int64_t compressed_stride,
                           uint32_t tokens, size_t selected, size_t extra_width,
                           int64_t batch_stride, int64_t token_stride,
                           int32_t* raw, int32_t* extra, int32_t* raw_lengths,
                           int32_t* extra_lengths, int64_t* write_slots) {
  const size_t row = blockIdx.x;
  const int64_t batch = blockIdx.x / tokens, t = blockIdx.x % tokens;
  const int64_t position = starts[batch] + t, slot = slots[batch];
  for (size_t j = threadIdx.x; j < window; j += blockDim.x) {
    const auto logical = max(int64_t{0}, position - window + 1) + j;
    raw[row * window + j] =
        slot >= 0 && logical <= position
            ? slot * raw_capacity + RingIndex(logical, raw_capacity)
            : -1;
  }
  const int64_t count =
      ratio == 4 ? (position + 1) / 4 : (ratio ? (position + 1) / 128 : 0);
  for (size_t j = threadIdx.x; j < extra_width; j += blockDim.x) {
    const int64_t logical =
        ratio == 4 && selected
            ? (j < selected
                   ? compressed[batch * batch_stride + t * token_stride + j]
                   : -1)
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
        slot < 0 ? -1 : slot * raw_capacity + RingIndex(position, raw_capacity);
  }
}

__global__ void BuildMany(Requests requests, int64_t window, int64_t ratio) {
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

}  // namespace infini::ops::moore_sparse_attention_indices_detail
