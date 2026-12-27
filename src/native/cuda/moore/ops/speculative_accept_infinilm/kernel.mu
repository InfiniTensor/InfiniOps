#include "kernel.cuh"

namespace infini::ops::moore_speculative_accept_detail {

// Stop at the first mismatch, or append the bonus token after a full match.
__global__ void Accept(const int64_t* draft, const int64_t* verified,
                       const int64_t* limits, size_t length, size_t width,
                       int64_t* out) {
  const size_t row = blockIdx.x;
  if (threadIdx.x) return;
  draft += row * length;
  verified += row * length;
  limits += row * width;
  out += row * (length + 3);
  size_t prefix = 1;
  while (prefix < length && draft[prefix] == verified[prefix - 1]) ++prefix;
  const int64_t correction = verified[prefix - 1];
  const size_t limit = static_cast<size_t>(limits[0] + limits[1]);
  size_t count = prefix + 1 < limit ? prefix + 1 : limit;
  for (size_t i = 0; i < length + 1; ++i) out[i + 2] = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto token = i < prefix ? draft[i] : correction;
    out[i + 2] = token;
    bool eos = false;
    for (size_t j = 2; j < width; ++j) eos |= token == limits[j];
    if (eos) {
      count = i + 1;
      break;
    }
  }
  out[0] = static_cast<int64_t>(count) - 1;
  out[1] = prefix < count ? prefix : count;
}

}  // namespace infini::ops::moore_speculative_accept_detail
