#ifndef INFINI_OPS_MOORE_MHC_HEAD_KERNEL_H_
#define INFINI_OPS_MOORE_MHC_HEAD_KERNEL_H_

#include <musa_bf16.h>
#include <musa_runtime.h>

#include "base/mhc_head.h"

namespace infini::ops {

namespace moore_mhc_head_detail {

// Official hc_head: FP32 projection/RMS/sigmoid/reduction, then BF16 output.
__global__ void Head(const __mt_bfloat16* input, const float* fn,
                     const float* scale, const float* base, __mt_bfloat16* out,
                     size_t hidden, float norm_eps, float hc_eps) {
  const size_t t = blockIdx.x, tid = threadIdx.x, width = 4 * hidden;
  float sums[5] = {};
  for (size_t h = tid; h < width; h += blockDim.x) {
    const float x = __bfloat162float(input[t * width + h]);
    sums[4] += x * x;
    for (int i = 0; i < 4; ++i) sums[i] += x * fn[i * width + h];
  }
  __shared__ float partial[5][256];
  __shared__ float pre[4];
  for (int i = 0; i < 5; ++i) partial[i][tid] = sums[i];
  __syncthreads();
  for (int stride = 128; stride; stride /= 2) {
    if (tid < stride)
      for (int i = 0; i < 5; ++i) partial[i][tid] += partial[i][tid + stride];
    __syncthreads();
  }
  if (tid < 4) {
    const float mix =
        partial[tid][0] * rsqrtf(partial[4][0] / width + norm_eps);
    pre[tid] = 1.0f / (1.0f + expf(-(mix * scale[0] + base[tid]))) + hc_eps;
  }
  __syncthreads();
  for (size_t h = tid; h < hidden; h += blockDim.x) {
    float y = 0;
    for (int i = 0; i < 4; ++i)
      y += pre[i] * __bfloat162float(input[t * width + i * hidden + h]);
    out[t * hidden + h] = __float2bfloat16_rn(y);
  }
}

}  // namespace moore_mhc_head_detail

template <>
class Operator<MhcHead, Device::Type::kMoore> : public MhcHead {
 public:
  bool capture_safe() const override { return true; }

  using MhcHead::MhcHead;

  void operator()(const Tensor input, const Tensor fn, const Tensor scale,
                  const Tensor base, const double norm_eps, const double hc_eps,
                  Tensor out) const override {
    mhc_detail::CheckDisjoint(out, {input, fn, scale, base});
    if (!input.size(0)) return;
    moore_mhc_head_detail::
        Head<<<input.size(0), 256, 0, static_cast<musaStream_t>(stream_)>>>(
            static_cast<const __mt_bfloat16*>(input.data()),
            static_cast<const float*>(fn.data()),
            static_cast<const float*>(scale.data()),
            static_cast<const float*>(base.data()),
            static_cast<__mt_bfloat16*>(out.data()), input.size(2), norm_eps,
            hc_eps);
    const auto status = musaGetLastError();
    assert(status == musaSuccess && "Moore `MhcHead` launch failed.");
  }
};

}  // namespace infini::ops
#endif
