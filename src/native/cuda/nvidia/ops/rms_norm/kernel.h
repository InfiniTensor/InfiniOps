#ifndef INFINI_OPS_NVIDIA_RMS_NORM_KERNEL_H_
#define INFINI_OPS_NVIDIA_RMS_NORM_KERNEL_H_

#include <cuda_bf16.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/rms_norm/kernel.h"

namespace infini::ops {

namespace nvidia_rms_norm_detail {

inline int LastPow2(int n) {
  int p = 1;
  while ((p << 1) <= n) p <<= 1;
  return p;
}

template <int kBlockWidth>
__device__ __forceinline__ void Bf16RmsNormRow(
    __nv_bfloat16* __restrict__ y_ptr, const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ w_ptr, int dim, float eps,
    float* smem_ptr) {
  const int nvec = dim >> 2;
  const uint2* x4 = reinterpret_cast<const uint2*>(x_ptr);
  const uint2* w4 = reinterpret_cast<const uint2*>(w_ptr);
  uint2* y4 = reinterpret_cast<uint2*>(y_ptr);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  // Cache up to 4 vec4s (16 bf16 values) per thread in registers so common
  // head/hidden shapes avoid a second global read.
  uint2 reg_x[4];
  int n_cached = 0;
  for (int i = threadIdx.x; i < nvec; i += kBlockWidth) {
    const uint2 v = x4[i];
    if (n_cached < 4) reg_x[n_cached] = v;
    ++n_cached;
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&v);
    const float f0 = __bfloat162float(b[0]);
    const float f1 = __bfloat162float(b[1]);
    const float f2 = __bfloat162float(b[2]);
    const float f3 = __bfloat162float(b[3]);
    acc0 = __fadd_rn(acc0, __fmul_rn(f0, f0));
    acc1 = __fadd_rn(acc1, __fmul_rn(f1, f1));
    acc2 = __fadd_rn(acc2, __fmul_rn(f2, f2));
    acc3 = __fadd_rn(acc3, __fmul_rn(f3, f3));
  }
  float val = __fadd_rn(__fadd_rn(__fadd_rn(acc0, acc1), acc2), acc3);

  float rms = 0.0f;
  if constexpr (kBlockWidth <= 32) {
#pragma unroll
    for (int offset = 1; offset < kBlockWidth; offset <<= 1) {
      val = __fadd_rn(val, __shfl_down_sync(0xffffffff, val, offset));
    }
    if (threadIdx.x == 0) {
      const float mean = __fmul_rn(val, 1.0f / static_cast<float>(dim));
      rms = rsqrtf(__fadd_rn(mean, eps));
    }
    rms = __shfl_sync(0xffffffff, rms, 0);
  } else {
    smem_ptr[threadIdx.x] = val;
    for (int offset = kBlockWidth >> 1; offset >= 32; offset >>= 1) {
      __syncthreads();
      if (threadIdx.x < offset) {
        val = __fadd_rn(val, smem_ptr[threadIdx.x + offset]);
        smem_ptr[threadIdx.x] = val;
      }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
#pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        val = __fadd_rn(val, __shfl_down_sync(0xffffffff, val, offset));
      }
      if (threadIdx.x == 0) {
        const float mean = __fmul_rn(val, 1.0f / static_cast<float>(dim));
        smem_ptr[0] = rsqrtf(__fadd_rn(mean, eps));
      }
    }
    __syncthreads();
    rms = smem_ptr[0];
  }

  int c = 0;
  for (int i = threadIdx.x; i < nvec; i += kBlockWidth) {
    const uint2 xv = (c < 4) ? reg_x[c] : x4[i];
    ++c;
    const uint2 wv = w4[i];
    const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
    const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
    uint2 yv;
    __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(&yv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      yb[j] = __float2bfloat16(__fmul_rn(
          __fmul_rn(__bfloat162float(xb[j]), rms), __bfloat162float(wb[j])));
    }
    y4[i] = yv;
  }
}

template <int kBlockWidth = 32>
__global__ void Bf16RmsNormWarpKernel(
    __nv_bfloat16* __restrict__ y, int64_t stride_y_batch,
    int64_t stride_y_nhead, const __nv_bfloat16* __restrict__ x,
    int64_t stride_x_batch, int64_t stride_x_nhead,
    const __nv_bfloat16* __restrict__ w, size_t total_rows, size_t nhead,
    int dim, float eps) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.y + threadIdx.y;
  if (row >= total_rows) return;
  const size_t batch_idx = row / nhead;
  const size_t head_idx = row % nhead;
  auto* y_ptr = y + batch_idx * stride_y_batch + head_idx * stride_y_nhead;
  const auto* x_ptr =
      x + batch_idx * stride_x_batch + head_idx * stride_x_nhead;
  Bf16RmsNormRow<kBlockWidth>(y_ptr, x_ptr, w, dim, eps, nullptr);
}

template <int kBlockWidth>
__global__ void Bf16RmsNormBlockKernel(
    __nv_bfloat16* __restrict__ y, int64_t stride_y_batch,
    int64_t stride_y_nhead, const __nv_bfloat16* __restrict__ x,
    int64_t stride_x_batch, int64_t stride_x_nhead,
    const __nv_bfloat16* __restrict__ w, size_t nhead, int dim, float eps) {
  __shared__ float smem[kBlockWidth];
  const size_t row = blockIdx.x;
  const size_t batch_idx = row / nhead;
  const size_t head_idx = row % nhead;
  auto* y_ptr = y + batch_idx * stride_y_batch + head_idx * stride_y_nhead;
  const auto* x_ptr =
      x + batch_idx * stride_x_batch + head_idx * stride_x_nhead;
  Bf16RmsNormRow<kBlockWidth>(y_ptr, x_ptr, w, dim, eps, smem);
}

}  // namespace nvidia_rms_norm_detail

template <>
class Operator<RmsNorm, Device::Type::kNvidia>
    : public CudaRmsNorm<Runtime<Device::Type::kNvidia>> {
 public:
  using Base = CudaRmsNorm<Runtime<Device::Type::kNvidia>>;
  using Base::Base;

  // Mixed weight types dispatch to kernels too; replay allocates no metadata.
  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    if (out.numel() == 0) return;

    const auto stride_input_batch = ndim_ >= 2 ? input_strides_[0] : 0;
    const auto stride_input_nhead = ndim_ >= 3 ? input_strides_[1] : 0;
    const auto stride_out_batch = ndim_ >= 2 ? out_strides_[0] : 0;
    const auto stride_out_nhead = ndim_ >= 3 ? out_strides_[1] : 0;

    const bool fast_bf16 =
        input.dtype() == DataType::kBFloat16 &&
        weight.dtype() == DataType::kBFloat16 &&
        out.dtype() == DataType::kBFloat16 && (dim_ % 4 == 0) && dim_ >= 128 &&
        dim_ <= static_cast<size_t>(INT32_MAX) &&
        (batch_size_ <= 1 || stride_input_batch % 4 == 0) &&
        (nhead_ <= 1 || stride_input_nhead % 4 == 0) &&
        (batch_size_ <= 1 || stride_out_batch % 4 == 0) &&
        (nhead_ <= 1 || stride_out_nhead % 4 == 0) &&
        (reinterpret_cast<std::uintptr_t>(input.data()) % 8 == 0) &&
        (reinterpret_cast<std::uintptr_t>(weight.data()) % 8 == 0) &&
        (reinterpret_cast<std::uintptr_t>(out.data()) % 8 == 0);

    if (!fast_bf16) {
      Base::operator()(input, weight, eps, out);
      return;
    }

    auto cuda_stream = static_cast<Runtime<Device::Type::kNvidia>::Stream>(
        stream_ ? stream_ : 0);
    const size_t total_rows = batch_size_ * nhead_;
    const int dim_i = static_cast<int>(dim_);
    const int nvec = dim_i >> 2;
    const int rows_i = total_rows < 512 ? static_cast<int>(total_rows) : 512;
    const int d0 = nvec < 512 ? nvidia_rms_norm_detail::LastPow2(nvec) : 512;
    const int d1 =
        rows_i < 512 ? nvidia_rms_norm_detail::LastPow2(rows_i) : 512;
    int bw = d0 < 32 ? d0 : 32;
    const int bh = d1 < (512 / bw) ? d1 : (512 / bw);
    bw = d0 < (512 / bh) ? d0 : (512 / bh);

    auto* y_ptr = reinterpret_cast<__nv_bfloat16*>(out.data());
    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(input.data());
    const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(weight.data());

    if (bw <= 32) {
      constexpr unsigned int kWarpsPerBlock = 4;
      const unsigned int grid_x = static_cast<unsigned int>(
          (total_rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
      nvidia_rms_norm_detail::Bf16RmsNormWarpKernel<32>
          <<<grid_x, dim3(32, kWarpsPerBlock), 0, cuda_stream>>>(
              y_ptr, stride_out_batch, stride_out_nhead, x_ptr,
              stride_input_batch, stride_input_nhead, w_ptr, total_rows, nhead_,
              dim_i, eps);
    } else if (bw <= 64) {
      nvidia_rms_norm_detail::Bf16RmsNormBlockKernel<64>
          <<<static_cast<unsigned int>(total_rows), 64, 0, cuda_stream>>>(
              y_ptr, stride_out_batch, stride_out_nhead, x_ptr,
              stride_input_batch, stride_input_nhead, w_ptr, nhead_, dim_i,
              eps);
    } else if (bw <= 128) {
      nvidia_rms_norm_detail::Bf16RmsNormBlockKernel<128>
          <<<static_cast<unsigned int>(total_rows), 128, 0, cuda_stream>>>(
              y_ptr, stride_out_batch, stride_out_nhead, x_ptr,
              stride_input_batch, stride_input_nhead, w_ptr, nhead_, dim_i,
              eps);
    } else if (bw <= 256) {
      nvidia_rms_norm_detail::Bf16RmsNormBlockKernel<256>
          <<<static_cast<unsigned int>(total_rows), 256, 0, cuda_stream>>>(
              y_ptr, stride_out_batch, stride_out_nhead, x_ptr,
              stride_input_batch, stride_input_nhead, w_ptr, nhead_, dim_i,
              eps);
    } else {
      nvidia_rms_norm_detail::Bf16RmsNormBlockKernel<512>
          <<<static_cast<unsigned int>(total_rows), 512, 0, cuda_stream>>>(
              y_ptr, stride_out_batch, stride_out_nhead, x_ptr,
              stride_input_batch, stride_input_nhead, w_ptr, nhead_, dim_i,
              eps);
    }
  }
};

}  // namespace infini::ops

#endif
