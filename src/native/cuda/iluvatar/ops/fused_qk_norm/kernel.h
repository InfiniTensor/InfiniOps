#pragma once

#include <climits>
#include <cmath>
#include <stdexcept>

#include "base/fused_qk_norm.h"
#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/binary_view.h"
#include "native/cuda/ops/rms_norm/kernel.cuh"

namespace infini::ops {

// Match split RmsNorm: one thread per element, CUB block reduction,
// then (x * weight) * rms in FP32. Larger RMS blocks only add zero warps.
static __global__ void IluvatarPackedQkNorm(__nv_bfloat16* qkv,
                                            const __nv_bfloat16* qw,
                                            const __nv_bfloat16* kw,
                                            size_t stride, int q_heads,
                                            int heads, float eps) {
  const int h = blockIdx.y + gridDim.y * blockIdx.z;
  if (h >= heads) return;
  auto* row = qkv + size_t(blockIdx.x) * stride + h * 128;
  const auto* weight = h < q_heads ? qw : kw;
  const float ss =
      SumSquared<128, Device::Type::kIluvatar, __nv_bfloat16, float>(row, 128);
  __shared__ float rms;
  if (!threadIdx.x) rms = rsqrtf(ss / 128.f + eps);
  __syncthreads();
  const int i = threadIdx.x;
  row[i] = __float2bfloat16(float(row[i]) * float(weight[i]) * rms);
}

template <>
class Operator<FusedQkNorm, Device::Type::kIluvatar> : public FusedQkNorm {
 public:
  using FusedQkNorm::FusedQkNorm;

  static bool supports(Tensor qkv, int64_t q, int64_t k, int64_t v, int64_t d,
                       float eps, Tensor qw, Tensor kw) {
    using namespace cuda_binary_view;
    if (qkv.device().type() != Device::Type::kIluvatar || qkv.ndim() != 2 ||
        qkv.dtype() != DataType::kBFloat16 || qkv.stride(1) != 1 || d != 128 ||
        q < 1 || k < 1 || v < 1 || q > 65535 || k > 65535 || v > 65535 ||
        qkv.size(1) != size_t((q + k + v) * d) ||
        qkv.stride(0) < (q + k + v) * d || qkv.size(0) > INT_MAX ||
        !std::isfinite(eps) || eps <= 0.f)
      return false;
    int device = -1;
    size_t bytes = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        device != qkv.device().index() || !SpanBytes(qkv, &bytes) ||
        reinterpret_cast<uintptr_t>(qkv.data()) % 2)
      return false;
    const auto valid_weight = [&](Tensor w) {
      size_t span = 0;
      return w.device() == qkv.device() && w.dtype() == qkv.dtype() &&
             w.ndim() == 1 && w.size(0) == 128 && w.stride(0) == 1 &&
             SpanBytes(w, &span) &&
             reinterpret_cast<uintptr_t>(w.data()) % 2 == 0 &&
             !Overlaps(qkv, bytes, w, span);
    };
    return valid_weight(qw) && valid_weight(kw);
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor qkv, int64_t q, int64_t k, int64_t v, int64_t d,
                  float eps, Tensor qw, Tensor kw) const override {
    if (!supports(qkv, q, k, v, d, eps, qw, kw))
      throw std::invalid_argument(
          "unsupported Iluvatar packed QK norm operands");
    if (!qkv.size(0)) return;
    const int z = q + k > 65535 ? 2 : 1;
    const dim3 grid(qkv.size(0), (q + k + z - 1) / z, z);
    IluvatarPackedQkNorm<<<grid, 128, 0, static_cast<cudaStream_t>(stream_)>>>(
        static_cast<__nv_bfloat16*>(qkv.data()),
        static_cast<const __nv_bfloat16*>(qw.data()),
        static_cast<const __nv_bfloat16*>(kw.data()), qkv.stride(0), q, q + k,
        eps);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }
};

}  // namespace infini::ops
