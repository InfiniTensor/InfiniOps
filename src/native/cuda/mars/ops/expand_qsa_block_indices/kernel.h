#ifndef INFINI_OPS_MARS_EXPAND_QSA_BLOCK_INDICES_KERNEL_H_
#define INFINI_OPS_MARS_EXPAND_QSA_BLOCK_INDICES_KERNEL_H_

#include "base/expand_qsa_block_indices.h"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops {

namespace mars_qsa_expand {
__device__ inline int64_t Read(const void* p, bool wide, int64_t i) {
  return wide ? static_cast<const int64_t*>(p)[i]
              : static_cast<const int32_t*>(p)[i];
}

static __global__ void Expand(const void* blocks, const void* positions,
                              const void* visible, int64_t ratio, int64_t topk,
                              int32_t* out, bool b64, bool p64, bool v64) {
  const int64_t r = blockIdx.x;
  const auto pos = Read(positions, p64, r);
  const auto count = Read(visible, v64, r);
  const auto full =
      count < 0 ? 0 : (count < topk / ratio ? count * ratio : topk);
  const auto end = pos >= 0 && pos < INT_MAX ? pos + 1 : 0;
  const auto tail = end % ratio;
  const auto width = topk + ratio;
  out += r * width;
  for (int64_t j = threadIdx.x; j < width - 1; j += blockDim.x) {
    int64_t id = -1;
    if (j < full) {
      const auto b = Read(blocks, b64, r * (topk / ratio) + j / ratio);
      if (b >= 0 && b <= (INT_MAX - j % ratio) / ratio)
        id = b * ratio + j % ratio;
    } else if (j < full + tail) {
      id = end - tail + j - full;
    }
    out[j] = id;
  }
  if (!threadIdx.x) out[width - 1] = full + tail;
}
}  // namespace mars_qsa_expand

template <>
class Operator<ExpandQsaBlockIndices, Device::Type::kMars>
    : public ExpandQsaBlockIndices {
 public:
  using ExpandQsaBlockIndices::ExpandQsaBlockIndices;
  bool capture_safe() const override { return true; }

  void operator()(const Tensor block_indices, const Tensor query_positions,
                  const Tensor visible_blocks, int64_t compress_ratio,
                  int64_t token_topk, Tensor out) const override {
    const auto stream =
        static_cast<Runtime<Device::Type::kMars>::Stream>(stream_);
    if (out.dtype() != DataType::kInt32 || out.size(0) > INT_MAX)
      throw std::invalid_argument(
          "expand_qsa_block_indices: Mars requires int32 output");
    if (!out.size(0)) return;
    mars_qsa_expand::Expand<<<out.size(0), 256, 0, stream>>>(
        block_indices.data(), query_positions.data(), visible_blocks.data(),
        compress_ratio, token_topk, static_cast<int32_t*>(out.data()),
        block_indices.dtype() == DataType::kInt64,
        query_positions.dtype() == DataType::kInt64,
        visible_blocks.dtype() == DataType::kInt64);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_EXPAND_QSA_BLOCK_INDICES_KERNEL_H_
