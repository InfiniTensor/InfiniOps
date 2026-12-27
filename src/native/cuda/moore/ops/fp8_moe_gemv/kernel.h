// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Moore Threads Technology Co., Ltd.
// Adapted from MooreThreads/vllm-musa v0.24.0 csrc/musa/gemv.mu,
// musa_gemv_kernel's FP8 vector loads, per-block scaling and shared reduction.
// Changes: FP8-only inputs, flat routed outputs, and InfiniOps submission.
#ifndef INFINI_OPS_MOORE_FP8_MOE_GEMV_KERNEL_H_
#define INFINI_OPS_MOORE_FP8_MOE_GEMV_KERNEL_H_

#include <musa_bf16.h>
#include <musa_fp8.h>
#include <musa_runtime.h>

#include "base/fp8_moe_gemv.h"

namespace infini::ops {
namespace moore_fp8_moe_gemv_detail {
__global__ void Gemv(const uint8_t* a, const uint8_t* b, const float* a_scale,
                     const float* b_scale, const int32_t* ids, size_t topk,
                     size_t n, size_t k, bool per_route, __mt_bfloat16* out) {
  constexpr int block_n = 16, block_k = 8, vlen = 16;
  const size_t token = blockIdx.z, route = token * topk + blockIdx.y;
  const size_t expert = ids[route];
  const size_t row = blockIdx.x * block_n + threadIdx.x / block_k;
  const size_t lane = threadIdx.x % block_k, input = per_route ? route : token;
  using Byte4 = unsigned char __attribute__((vector_size(4)));
  float partial[4] = {};
  for (size_t col = 0; col < k; col += block_k * vlen) {
    uint8_t av[vlen], bv[vlen];
    *reinterpret_cast<uint4*>(av) =
        *reinterpret_cast<const uint4*>(a + input * k + col + lane * vlen);
    *reinterpret_cast<uint4*>(bv) = *reinterpret_cast<const uint4*>(
        b + (expert * n + row) * k + col + lane * vlen);
    const float scale =
        a_scale[input * (k / 128) + col / 128] *
        b_scale[(expert * (n / 128) + row / 128) * (k / 128) + col / 128];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const auto ah =
          __musa_e4m32f16_rn_bst4(reinterpret_cast<const Byte4*>(av)[i]);
      const auto bh =
          __musa_e4m32f16_rn_bst4(reinterpret_cast<const Byte4*>(bv)[i]);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        partial[i] +=
            scale * static_cast<float>(ah[j]) * static_cast<float>(bh[j]);
    }
  }
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) sum += partial[i];
  __shared__ float shared[block_n * block_k];
  shared[threadIdx.x] = sum;
  __syncthreads();
  if (threadIdx.x < block_n) {
    sum = 0;
#pragma unroll
    for (int i = 0; i < block_k; ++i) sum += shared[threadIdx.x * block_k + i];
    out[route * n + blockIdx.x * block_n + threadIdx.x] = __float2bfloat16(sum);
  }
}
}  // namespace moore_fp8_moe_gemv_detail

template <>
class Operator<Fp8MoeGemv, Device::Type::kMoore> : public Fp8MoeGemv {
 public:
  bool capture_safe() const override { return true; }
  using Fp8MoeGemv::Fp8MoeGemv;
  void operator()(const Tensor a, const Tensor b, const Tensor a_scale,
                  const Tensor b_scale, const Tensor ids,
                  Tensor out) const override {
    moore_fp8_moe_gemv_detail::
        Gemv<<<dim3(b.size(1) / 16, ids.size(1), ids.size(0)), 128, 0,
               static_cast<musaStream_t>(stream_)>>>(
            static_cast<const uint8_t*>(a.data()),
            static_cast<const uint8_t*>(b.data()),
            static_cast<const float*>(a_scale.data()),
            static_cast<const float*>(b_scale.data()),
            static_cast<const int32_t*>(ids.data()), ids.size(1), b.size(1),
            b.size(2), a.size(0) != ids.size(0),
            static_cast<__mt_bfloat16*>(out.data()));
    assert(musaGetLastError() == musaSuccess);
  }
};
}  // namespace infini::ops
#endif
