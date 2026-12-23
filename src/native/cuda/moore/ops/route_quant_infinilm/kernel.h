#ifndef INFINI_OPS_MOORE_ROUTE_QUANT_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_ROUTE_QUANT_INFINILM_KERNEL_H_

#include "base/route_quant_infinilm.h"
#include "native/cuda/moore/ops/block_quant/group.cuh"
#include "native/cuda/moore/ops/topk_softplus_sqrt_fp8/decode.cuh"

namespace infini::ops {
namespace moore_route_quant_detail {
__global__ void RouteAndPack(const float* logits, const float* bias,
                             const __mt_bfloat16* input, float scale,
                             float* weights, int32_t* indices, uint8_t* bytes,
                             float* scales, unsigned tokens) {
  // Whole CTAs take the same branch, including the barriers in DecodeRow.
  if (blockIdx.x < tokens)
    moore_topk_softplus_sqrt_fp8_detail::DecodeRow(logits, bias, scale, weights,
                                                   indices);
  else
    moore_block_quant_detail::QuantizeGroup<__mt_bfloat16, 128>(
        input, bytes, scales, tokens * 32, blockIdx.x - tokens);
}
}  // namespace moore_route_quant_detail

template <>
class Operator<RouteQuantInfinilm, Device::Type::kMoore>
    : public RouteQuantInfinilm {
 public:
  using RouteQuantInfinilm::RouteQuantInfinilm;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor logits, const Tensor bias, const Tensor input,
                  float scale, Tensor weights, Tensor indices, Tensor bytes,
                  Tensor scales) const override {
    const auto tokens = input.size(0);
    if (!tokens) return;
    // One routing block plus four blocks of eight FP8 groups per token.
    moore_route_quant_detail::RouteAndPack<<<
        tokens * 5, 256, 0, static_cast<musaStream_t>(stream_)>>>(
        static_cast<const float*>(logits.data()),
        static_cast<const float*>(bias.data()),
        static_cast<const __mt_bfloat16*>(input.data()), scale,
        static_cast<float*>(weights.data()),
        static_cast<int32_t*>(indices.data()),
        static_cast<uint8_t*>(bytes.data()), static_cast<float*>(scales.data()),
        tokens);
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error("Moore route and activation launch failed");
  }
};
}  // namespace infini::ops
#endif
