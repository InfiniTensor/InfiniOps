#ifndef INFINI_OPS_MOORE_MOE_PERMUTE_FP8_KERNEL_H_
#define INFINI_OPS_MOORE_MOE_PERMUTE_FP8_KERNEL_H_

#include <musa_runtime.h>

#include "base/moe_permute_fp8.h"

namespace infini::ops {
namespace moore_moe_permute_fp8_detail {
template <int K>
__global__ void Permute(const uint8_t* hidden, const float* scale,
                        const int32_t* ids, const float* weights,
                        const int32_t* sorted, const int32_t* experts,
                        const int32_t* total, size_t routes, size_t k,
                        size_t width, size_t block_size, size_t rows,
                        uint8_t* packed, float* packed_scale,
                        float* packed_weights, int32_t* expert_rows,
                        int32_t* inverse) {
  const size_t row = blockIdx.x * 4 + threadIdx.x / 32;
  const size_t lane = threadIdx.x % 32;
  if (row >= rows) return;
  const int32_t slot = sorted[row];
  const size_t topk = K ? K : k;
  const size_t token = slot / topk;
  const bool valid = row < *total && slot >= 0 && slot < routes;
  const int32_t expert = row < *total ? experts[row / block_size] : -1;
  if (lane == 0) {
    expert_rows[row] = expert;
    packed_weights[row] = valid ? weights[slot] : 0;
    if (valid) {
      size_t rank = 0;
      for (size_t j = 0; j < topk; ++j)
        rank += ids[token * topk + j] < ids[slot];
      inverse[token * topk + rank] = row;
    }
  }
  if ((reinterpret_cast<uintptr_t>(hidden) |
       reinterpret_cast<uintptr_t>(packed)) %
          16 ==
      0) {
    const auto input = reinterpret_cast<const uint4*>(hidden);
    const auto output = reinterpret_cast<uint4*>(packed);
    for (size_t col = lane; col < width / 16; col += 32)
      output[row * (width / 16) + col] =
          valid ? input[token * (width / 16) + col] : make_uint4(0, 0, 0, 0);
  } else {
    for (size_t col = lane; col < width; col += 32)
      packed[row * width + col] =
          valid ? hidden[token * width + col] : uint8_t{0};
  }
  for (size_t col = lane; col < width / 128; col += 32)
    packed_scale[row * (width / 128) + col] =
        valid ? scale[token * (width / 128) + col] : 1.0f;
}
}  // namespace moore_moe_permute_fp8_detail
template <>
class Operator<MoePermuteFp8, Device::Type::kMoore> : public MoePermuteFp8 {
 public:
  using MoePermuteFp8::MoePermuteFp8;
  void operator()(const Tensor hidden, const Tensor scale, const Tensor ids,
                  const Tensor weights, const Tensor sorted,
                  const Tensor experts, const Tensor total,
                  const int64_t block_size, Tensor packed, Tensor packed_scale,
                  Tensor packed_weights, Tensor expert_rows,
                  Tensor inverse) const override {
    if (!packed.size(0)) return;
    const auto kernel = ids.size(1) == 6
                            ? moore_moe_permute_fp8_detail::Permute<6>
                            : moore_moe_permute_fp8_detail::Permute<0>;
    kernel<<<(packed.size(0) + 3) / 4, 128, 0,
             static_cast<musaStream_t>(stream_)>>>(
        static_cast<const uint8_t*>(hidden.data()),
        static_cast<const float*>(scale.data()),
        static_cast<const int32_t*>(ids.data()),
        static_cast<const float*>(weights.data()),
        static_cast<const int32_t*>(sorted.data()),
        static_cast<const int32_t*>(experts.data()),
        static_cast<const int32_t*>(total.data()), ids.numel(), ids.size(1),
        hidden.size(1), block_size, packed.size(0),
        static_cast<uint8_t*>(packed.data()),
        static_cast<float*>(packed_scale.data()),
        static_cast<float*>(packed_weights.data()),
        static_cast<int32_t*>(expert_rows.data()),
        static_cast<int32_t*>(inverse.data()));
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess && "Moore MoePermuteFp8 launch failed.");
  }
};
}  // namespace infini::ops
#endif
