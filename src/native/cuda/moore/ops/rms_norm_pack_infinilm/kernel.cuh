#ifndef INFINI_OPS_MOORE_RMS_NORM_PACK_INFINILM_KERNEL_CUH_
#define INFINI_OPS_MOORE_RMS_NORM_PACK_INFINILM_KERNEL_CUH_

#include "native/cuda/moore/ops/block_quant/group.cuh"
#include "native/cuda/ops/rms_norm/kernel.cuh"

namespace infini::ops::moore_rms_norm_pack_detail {

// The same normalized 1024-channel query feeds attention and the indexer.
// Preserve the original RMS reduction and BF16 rounding before conversion.
template <int Threads>
__global__ void PackQuery(const __mt_bfloat16* x, size_t stride,
                          const __mt_bfloat16* weight, float eps,
                          uint8_t* packed, float* scales) {
  constexpr auto device = Device::Type::kMoore;
  using B = __mt_bfloat16;
  using Convert = Caster<device>;
  const size_t row = blockIdx.x;
  const auto* input = x + row * stride;
  const float ss = SumSquared<Threads, device, B, float>(input, 1024);
  __shared__ float inverse;
  __shared__ B normalized[1024];
  if (!threadIdx.x) inverse = rsqrtf(ss / 1024.f + eps);
  __syncthreads();
  for (int i = threadIdx.x; i < 1024; i += Threads)
    normalized[i] = Convert::Cast<B>(Convert::Cast<float>(input[i]) *
                                     Convert::Cast<float>(weight[i]) * inverse);
  __syncthreads();
  for (int block = 0; block < 256; block += Threads)
    moore_block_quant_detail::QuantizeGroup<B, 128>(
        normalized, packed + row * 1024, scales + row * 8, 8, block / Threads);
}
}  // namespace infini::ops::moore_rms_norm_pack_detail
#endif
