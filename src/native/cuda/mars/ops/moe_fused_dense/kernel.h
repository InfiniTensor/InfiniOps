#ifndef INFINI_OPS_MARS_MOE_FUSED_DENSE_KERNEL_H_
#define INFINI_OPS_MARS_MOE_FUSED_DENSE_KERNEL_H_

#include "native/cuda/mars/blas.h"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/ops/moe_fused_dense/kernel.h"

namespace infini::ops {
namespace mars_routed {

using Convert = Caster<Device::Type::kMars>;

__device__ inline float Reduce(float v) {
  for (int d = 16; d; d >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, d, 32);
  return v;
}

// One CTA transfers one 2048-element BF16 row.
static __global__ void PackRows(const uint4* x, const int* sorted, int* perm,
                                uint4* packed, int pairs, int k) {
  const int row = blockIdx.x;
  const int pair = sorted[row];
  uint4 data = {};
  if (pair >= 0 && pair < pairs) {
    if (!threadIdx.x) perm[pair] = row;
    data = x[size_t(pair / k) * 256 + threadIdx.x];
  }
  packed[size_t(row) * 256 + threadIdx.x] = data;
}

static __global__ void MergeRows(const uint4* y, uint4* out, const int* perm,
                                 const float* weights, int k) {
  const int token = blockIdx.x;
  float acc[8] = {};
  for (int r = 0; r < k; ++r) {
    const int pair = token * k + r;
    const int row = perm[pair];
    if (row < 0) continue;
    uint4 data = y[size_t(row) * 256 + threadIdx.x];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      acc[j] += __bfloat162float(reinterpret_cast<__hpcc_bfloat16*>(&data)[j]) *
                weights[pair];
  }
  uint4 result;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    reinterpret_cast<__hpcc_bfloat16*>(&result)[j] = __float2bfloat16(acc[j]);
  out[size_t(token) * 256 + threadIdx.x] = result;
}

// Use the original route order so replay never depends on host expert counts.
// Each warp computes one channel of a routed projection.
template <typename T>
__global__ void Activate(const T* x, const T* w, const int* ids, const T* bias,
                         float* act, int64_t h, int64_t m, int k, int experts) {
  const int lane = threadIdx.x % 32;
  const int64_t p = blockIdx.x, j = blockIdx.y * 8 + threadIdx.x / 32;
  const int64_t e = ids[p];
  if (j >= m || e < 0 || e >= experts) return;
  const int64_t row = e * 2 * m + j;
  float gate = 0, up = 0;
  for (int64_t i = lane; i < h; i += 32) {
    float a = Convert::Cast<float>(x[(p / k) * h + i]);
    gate += a * Convert::Cast<float>(w[row * h + i]);
    up += a * Convert::Cast<float>(w[(row + m) * h + i]);
  }
  gate = Reduce(gate);
  up = Reduce(up);
  if (!lane) {
    if (bias) {
      gate += Convert::Cast<float>(bias[row]);
      up += Convert::Cast<float>(bias[row + m]);
    }
    act[p * m + j] = gate / (1.f + expf(-gate)) * up;
  }
}

template <typename T>
__global__ void Combine(const float* act, const T* w, const int* ids,
                        const float* weights, const T* bias, T* out, int64_t h,
                        int64_t m, int k, int experts) {
  const int lane = threadIdx.x % 32;
  const int64_t n = blockIdx.x, j = blockIdx.y * 8 + threadIdx.x / 32;
  if (j >= h) return;
  float acc = 0;
  for (int r = 0; r < k; ++r) {
    const int64_t p = n * k + r, e = ids[p];
    if (e < 0 || e >= experts) continue;
    const int64_t row = e * h + j;
    float sum = 0;
    for (int64_t i = lane; i < m; i += 32)
      sum += act[p * m + i] * Convert::Cast<float>(w[row * m + i]);
    sum = Reduce(sum);
    if (!lane)
      acc += weights[p] * (sum + (bias ? Convert::Cast<float>(bias[row]) : 0.f));
  }
  if (!lane) out[n * h + j] = Convert::Cast<T>(acc);
}

// TP4 decode: one warp per channel, vectorized across the hidden dimension.
// Keep the intermediate in FP32, matching the general routed kernel.
template <typename T>
__global__ void Activate128(const T* x, const T* w, const int* ids,
                            float* act, int k, int experts) {
  const int p = blockIdx.y;
  const int j = blockIdx.x * 8 + threadIdx.x / 32;
  const int e = ids[p];
  if (e < 0 || e >= experts) return;
  const int lane = threadIdx.x & 31;
  const T* row = w + (int64_t{e} * 256 + j) * 2048;
  const T* input = x + p / k * 2048;
  float gate = 0.f, up = 0.f;
#pragma unroll 4
  for (int i = lane * 8; i < 2048; i += 256) {
    const uint4 xv = *reinterpret_cast<const uint4*>(input + i);
    const uint4 gv = *reinterpret_cast<const uint4*>(row + i);
    const uint4 uv = *reinterpret_cast<const uint4*>(row + 128 * 2048 + i);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      float a = Convert::Cast<float>(reinterpret_cast<const T*>(&xv)[t]);
      gate += a * Convert::Cast<float>(reinterpret_cast<const T*>(&gv)[t]);
      up += a * Convert::Cast<float>(reinterpret_cast<const T*>(&uv)[t]);
    }
  }
  gate = Reduce(gate);
  up = Reduce(up);
  if (!lane) act[p * 128 + j] = gate / (1.f + expf(-gate)) * up;
}

template <typename T, int K>
__global__ void Combine128(const float* act, const T* w, const int* ids,
                           const float* weights, T* out, int experts) {
  const int n = blockIdx.y, j = blockIdx.x * 8 + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  float acc = 0.f;
#pragma unroll
  for (int r = 0; r < K; ++r) {
    const int p = n * K + r, e = ids[p];
    if (e < 0 || e >= experts) continue;
    const auto* row = w + (int64_t{e} * 2048 + j) * 128;
    const uint2 vec = *reinterpret_cast<const uint2*>(row + lane * 4);
    const float4 av = *reinterpret_cast<const float4*>(act + p * 128 + lane * 4);
    float sum = 0.f;
#pragma unroll
    for (int t = 0; t < 4; ++t)
      sum += reinterpret_cast<const float*>(&av)[t] *
             Convert::Cast<float>(reinterpret_cast<const T*>(&vec)[t]);
    acc += weights[p] * sum;
  }
  acc = Reduce(acc);
  if (!lane) out[n * 2048 + j] = Convert::Cast<T>(acc);
}

// One entry per padded expert block. Extra capacity maps to valid scratch
// buffers and is ignored by the inverse permutation.
template <typename T>
__global__ void BlockPointers(const int* experts, const int* total, int count,
                              int blocks, int block, const T* w13, const T* w2,
                              T* x, T* gu, T* act, T* y, void** ptr) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= blocks) return;
  const int row = i * block;
  const int id = row < total[0] ? experts[i] : -1;
  const int64_t e = id >= 0 && id < count ? id : 0;
  ptr[i] = const_cast<T*>(w13 + e * 256 * 2048);
  ptr[i + blocks] = x + int64_t{row} * 2048;
  ptr[i + 2 * blocks] = gu + int64_t{row} * 256;
  ptr[i + 3 * blocks] = const_cast<T*>(w2 + e * 2048 * 128);
  ptr[i + 4 * blocks] = act + int64_t{row} * 128;
  ptr[i + 5 * blocks] = y + int64_t{row} * 2048;
}
}  // namespace mars_routed

template <>
class Operator<MoeFusedDense, Device::Type::kMars>
    : public CudaMoeFusedDense<Blas<Device::Type::kMars>> {
  using Base = CudaMoeFusedDense<Blas<Device::Type::kMars>>;

 public:
  using Base::Base;
  bool capture_safe() const override { return true; }

  size_t workspace_size_in_bytes() const override {
    return Base::workspace_size_in_bytes() +
           6 * sizeof(void*) * (metadata_[6].numel() / 16);
  }

  void operator()(Tensor out, const Tensor x, const Tensor w13, const Tensor w2,
                  const Tensor weights, const Tensor ids, const Tensor sorted,
                  const Tensor experts, const Tensor total, size_t block,
                  const std::optional<Tensor> bias1,
                  const std::optional<Tensor> bias2) const override {
    auto stream = reinterpret_cast<hcStream_t>(stream_);
    hcStreamCaptureStatus status = hcStreamCaptureStatusNone;
    if (stream && hcStreamIsCapturing(stream, &status) != hcSuccess)
      INFINI_OPS_INVALID("Cannot query Mars stream capture status");
    if (status == hcStreamCaptureStatusNone && !bias1 && !bias2) {
      if (block == 16 && x.size(0) >= 128 && x.size(1) == 2048 &&
          w2.size(2) == 128 && x.dtype() == DataType::kBFloat16 &&
          workspace_ && workspace_size_in_bytes_ >= workspace_size_in_bytes()) {
        Invocation(out, x, w13, w2, weights, ids, sorted, experts, total, block,
                   bias1, bias2);
        Prefill(out, x, w13, w2, weights, ids, sorted, experts, total, stream);
        return;
      }
      Base::operator()(out, x, w13, w2, weights, ids, sorted, experts, total,
                       block, bias1, bias2);
      return;
    }
    Invocation(out, x, w13, w2, weights, ids, sorted, experts, total, block,
               bias1, bias2);
    const int n = x.size(0), h = x.size(1), m = w2.size(2);
    const int k = ids.size(1), e = w13.size(0);
    moe_detail::Workspace(workspace_, workspace_size_in_bytes_,
                          sizeof(float) * n * k * m,
                          {out, x, w13, w2, weights, ids, sorted, experts, total});
    auto act = reinterpret_cast<float*>(workspace_);
    DispatchFunc<List<DataType::kFloat16, DataType::kBFloat16>>(
        {static_cast<int64_t>(x.dtype())},
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kMars, ListGet<0>(tag)>;
          const auto routes = reinterpret_cast<const int*>(ids.data());
          if (h == 2048 && m == 128 && n <= 16 && (k == 8 || k == 9) &&
              !bias1 && !bias2 &&
              !(reinterpret_cast<uintptr_t>(x.data()) % 16) &&
              !(reinterpret_cast<uintptr_t>(w13.data()) % 16) &&
              !(reinterpret_cast<uintptr_t>(w2.data()) % 8) &&
              !(reinterpret_cast<uintptr_t>(act) % 16)) {
            mars_routed::Activate128<T><<<dim3(16, n * k), 256, 0, stream>>>(
                reinterpret_cast<const T*>(x.data()),
                reinterpret_cast<const T*>(w13.data()), routes, act, k, e);
            auto combine = [&](auto count) {
              mars_routed::Combine128<T, decltype(count)::value>
                  <<<dim3(256, n), 256, 0, stream>>>(
                      act, reinterpret_cast<const T*>(w2.data()), routes,
                      reinterpret_cast<const float*>(weights.data()),
                      reinterpret_cast<T*>(out.data()), e);
            };
            if (k == 9)
              combine(std::integral_constant<int, 9>{});
            else
              combine(std::integral_constant<int, 8>{});
            return;
          }
          mars_routed::Activate<T><<<dim3(n * k, (m + 7) / 8), 256, 0, stream>>>(
              reinterpret_cast<const T*>(x.data()),
              reinterpret_cast<const T*>(w13.data()), routes,
              bias1 ? reinterpret_cast<const T*>(bias1->data()) : nullptr,
              act, h, m, k, e);
          mars_routed::Combine<T><<<dim3(n, (h + 7) / 8), 256, 0, stream>>>(
              act, reinterpret_cast<const T*>(w2.data()), routes,
              reinterpret_cast<const float*>(weights.data()),
              bias2 ? reinterpret_cast<const T*>(bias2->data()) : nullptr,
              reinterpret_cast<T*>(out.data()), h, m, k, e);
        },
        "Mars MoeFusedDense");
    if (hcGetLastError() != hcSuccess)
      INFINI_OPS_INVALID("Mars MoeFusedDense launch failed");
  }

 private:
  void Prefill(Tensor out, const Tensor x, const Tensor w13, const Tensor w2,
               const Tensor weights, const Tensor ids, const Tensor sorted,
               const Tensor experts, const Tensor total, hcStream_t stream) const {
    constexpr auto dev = Device::Type::kMars;
    using T = TypeMapType<dev, DataType::kBFloat16>;
    using namespace moe_fused_dense_detail;
    const int n = x.size(0), k = ids.size(1);
    const int blocks = sorted.numel() / 16, rows = blocks * 16;
    auto* buf = reinterpret_cast<uint8_t*>(workspace_);
    int* perm = Advance<int>(buf, n * k);
    T* packed = Advance<T>(buf, rows * 2048);
    T* gu = Advance<T>(buf, rows * 256);
    T* act = Advance<T>(buf, rows * 128);
    T* y = Advance<T>(buf, rows * 2048);
    auto** ptr = reinterpret_cast<void**>(buf);
    if (hcMemsetAsync(perm, 0xff, n * k * sizeof(int), stream) != hcSuccess)
      INFINI_OPS_INVALID("Mars MoE permutation initialization failed");
    const bool aligned = !((reinterpret_cast<uintptr_t>(x.data()) |
                            reinterpret_cast<uintptr_t>(out.data()) |
                            reinterpret_cast<uintptr_t>(packed) |
                            reinterpret_cast<uintptr_t>(y)) & 15);
    if (aligned)
      mars_routed::PackRows<<<rows, 256, 0, stream>>>(
          static_cast<const uint4*>(x.data()), static_cast<const int*>(sorted.data()),
          perm, reinterpret_cast<uint4*>(packed), n * k, k);
    else
      PackHiddenAlignedKernel<dev, T><<<rows, 256, 0, stream>>>(
        static_cast<const T*>(x.data()), static_cast<const int*>(sorted.data()),
        perm, packed, n * k, k, 2048, rows);
    mars_routed::BlockPointers<T><<<(blocks + 255) / 256, 256, 0, stream>>>(
        static_cast<const int*>(experts.data()), static_cast<const int*>(total.data()),
        w13.size(0), blocks, 16, static_cast<const T*>(w13.data()),
        static_cast<const T*>(w2.data()), packed, gu, act, y, ptr);
    auto handle = Base::GetHandle();
    if (hcblasSetStream(handle, stream) != HCBLAS_STATUS_SUCCESS)
      INFINI_OPS_INVALID("Mars MoE stream binding failed");
    auto gemm = [&](void** p, int m, int depth) {
      const float alpha = 1.f, beta = 0.f;
      if (hcblasGemmBatchedEx(handle, HCBLAS_OP_T, HCBLAS_OP_N, m, 16, depth,
              &alpha, p, HPCC_R_16BF, depth, p + blocks, HPCC_R_16BF, depth,
              &beta, p + 2 * blocks, HPCC_R_16BF, m, blocks,
              HCBLAS_COMPUTE_32F, HCBLAS_GEMM_DEFAULT) != HCBLAS_STATUS_SUCCESS)
        INFINI_OPS_INVALID("Mars batched expert projection failed");
    };
    gemm(ptr, 256, 2048);
    SwigluKernel<dev, T><<<(rows * 128 + 255) / 256, 256, 0, stream>>>(
        gu, act, rows, 128);
    gemm(ptr + 3 * blocks, 2048, 128);
    if (aligned)
      mars_routed::MergeRows<<<n, 256, 0, stream>>>(
          reinterpret_cast<const uint4*>(y), static_cast<uint4*>(out.data()),
          perm, static_cast<const float*>(weights.data()), k);
    else
      ApplyShuffleMulSumKernel<dev, T><<<n, 256, 0, stream>>>(
        y, static_cast<T*>(out.data()), perm,
        static_cast<const float*>(weights.data()), n, k, 2048);
    if (hcGetLastError() != hcSuccess)
      INFINI_OPS_INVALID("Mars batched MoE launch failed");
  }
};
}  // namespace infini::ops
#endif
