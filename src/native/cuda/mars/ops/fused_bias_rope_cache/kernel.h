#pragma once
#include "base/fused_bias_rope_cache.h"
#include "native/cuda/mars/caster.cuh"
namespace infini::ops {
namespace {
using BiasRopeBf16 = __hpcc_bfloat16;
__device__ inline BiasRopeBf16 AddBias(BiasRopeBf16 x, BiasRopeBf16 b) {
  return __float2bfloat16(__bfloat162float(x) + __bfloat162float(b));
}
__global__ void BiasRopeStore(BiasRopeBf16* q, const BiasRopeBf16* k,
                              const BiasRopeBf16* v, const BiasRopeBf16* bias,
                              const int64_t* positions,
                              const BiasRopeBf16* table, const int64_t* slots,
                              BiasRopeBf16* kc, BiasRopeBf16* vc, int64_t qs,
                              int64_t ks, int64_t vs, int64_t capacity,
                              bool head_major) {
  const int row = blockIdx.x, heads = gridDim.y / 2, j = threadIdx.x;
  const bool key = blockIdx.y >= heads;
  const int offset = (blockIdx.y % heads) * 128 + j;
  const int64_t slot = slots[row];
  if (key && (slot < 0 || slot >= capacity)) return;
  const auto* input = (key ? k + row * ks : q + row * qs) + offset;
  const auto* b = bias + blockIdx.y * 128 + j;
  const auto* cs = table + positions[row] * 128 + j;
  const float c = __bfloat162float(cs[0]), s = __bfloat162float(cs[64]);
  const float x = __bfloat162float(AddBias(input[0], b[0]));
  const float y = __bfloat162float(AddBias(input[64], b[64]));
  const auto index =
      head_major
          ? ((slot / 256 * heads + blockIdx.y % heads) * 256 + slot % 256) *
                    128 +
                j
          : slot * heads * 128 + offset;
  auto* out = key ? kc + index : q + row * qs + offset;
  out[0] = __float2bfloat16(x * c - y * s);
  out[64] = __float2bfloat16(y * c + x * s);
  if (key) {
    auto* dst = vc + index;
    auto* src = v + row * vs + offset;
    dst[0] = AddBias(src[0], b[heads * 128]);
    dst[64] = AddBias(src[64], b[heads * 128 + 64]);
  }
}
}  // namespace
template <>
class Operator<FusedBiasRopeCache, Device::Type::kMars> final
    : public FusedBiasRopeCache {
 public:
  using FusedBiasRopeCache::FusedBiasRopeCache;
  bool capture_safe() const override { return true; }
  void operator()(Tensor q, const Tensor k, const Tensor v, const Tensor bias,
                  const Tensor positions, const Tensor table,
                  const Tensor slots, Tensor kc, Tensor vc) const override {
    if (!q.size(0)) return;
    using B = BiasRopeBf16;
    BiasRopeStore<<<dim3(q.size(0), 2 * q.size(1)), 64, 0,
                    static_cast<hcStream_t>(stream_)>>>(
        static_cast<B*>(q.data()), static_cast<const B*>(k.data()),
        static_cast<const B*>(v.data()), static_cast<const B*>(bias.data()),
        static_cast<const int64_t*>(positions.data()),
        static_cast<const B*>(table.data()),
        static_cast<const int64_t*>(slots.data()), static_cast<B*>(kc.data()),
        static_cast<B*>(vc.data()), q.stride(0), k.stride(0), v.stride(0),
        kc.size(0) * kc.size(1), !kc.IsContiguous());
    if (hcGetLastError() != hcSuccess)
      throw std::runtime_error("Mars fused bias RoPE cache launch failed");
  }
};
}  // namespace infini::ops
