#ifndef INFINI_OPS_MOORE_BLOCK_DEQUANT_KERNEL_H_
#define INFINI_OPS_MOORE_BLOCK_DEQUANT_KERNEL_H_

#include "base/block_dequant.h"
#include "native/cuda/moore/low_precision.cuh"

namespace infini::ops {
namespace moore_dequant_detail {
__global__ void Dequant(const uint8_t* input, const void* scale, float* out,
                        size_t count, size_t n, size_t block_rows,
                        size_t block_cols, bool fp4, bool float_scale) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const size_t row = i / n, col = i % n;
  const size_t scale_cols = (n + block_cols - 1) / block_cols;
  const auto scale_index = (row / block_rows) * scale_cols + col / block_cols;
  const float s = float_scale
                      ? static_cast<const float*>(scale)[scale_index]
                      : moore_low_precision::DecodeE8m0(
                            static_cast<const uint8_t*>(scale)[scale_index]);
  const float value = fp4 ? moore_low_precision::DecodeE2m1(
                                (input[i / 2] >> ((i % 2) * 4)) & 15)
                          : moore_low_precision::DecodeE4m3(input[i]);
  out[i] = value * s;
}
}  // namespace moore_dequant_detail
template <>
class Operator<BlockDequant, Device::Type::kMoore> : public BlockDequant {
 public:
  using BlockDequant::BlockDequant;
  void operator()(const Tensor input, const Tensor scale,
                  const std::string format,
                  const std::vector<int64_t> block_shape,
                  Tensor out) const override {
    CheckAlias(input, scale, out);
    if (!out.numel()) return;
    moore_dequant_detail::Dequant<<<(out.numel() + 255) / 256, 256, 0,
                                    static_cast<musaStream_t>(stream_)>>>(
        static_cast<const uint8_t*>(input.data()), scale.data(),
        static_cast<float*>(out.data()), out.numel(), out.size(1),
        block_shape[0], block_shape[1], format == "e2m1",
        scale.dtype() == DataType::kFloat32);
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error("Moore BlockDequant launch failed");
  }
};
}  // namespace infini::ops
#endif
