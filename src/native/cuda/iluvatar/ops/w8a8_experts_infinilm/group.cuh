#pragma once
#include <ixinfer.h>

#include <algorithm>

namespace infini::ops::v4_grouped {
using BF = __nv_bfloat16;
using Conv = Caster<Device::Type::kIluvatar>;

// Invalid routes have zero contribution. Map them to a valid expert so the
// grouped GEMM still receives exactly R rows (including graph padding).
static __global__ void Sort(const int64_t* ids, int* counts, int* order,
                            int routes, int* inverse) {
  __shared__ int cursor[256];
  const int t = threadIdx.x;
  cursor[t] = 0;
  __syncthreads();
  for (int i = t; i < routes; i += 256)
    atomicAdd(cursor + (uint64_t(ids[i]) < 256 ? ids[i] : 0), 1);
  __syncthreads();
  // Compute the exclusive offsets in two levels. The eight warp totals
  // replace the shared-memory scan's two block barriers at every stride.
  __shared__ int totals[8];
  const int lane = t & 31;
  const int warp = t >> 5;
  const int count = cursor[t];
  counts[t] = count;
  int sum = count;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    int add = __shfl_up_sync(0xffffffffu, sum, d, 32);
    if (lane >= d) sum += add;
  }
  if (lane == 31) totals[warp] = sum;
  __syncthreads();
  int base = lane < warp ? totals[lane] : 0;
#pragma unroll
  for (int d = 4; d > 0; d >>= 1)
    base += __shfl_xor_sync(0xffffffffu, base, d, 8);
  cursor[t] = sum - count + __shfl_sync(0xffffffffu, base, 0, 32);
  __syncthreads();
  for (int i = t; i < routes; i += 256) {
    const int dst =
        atomicAdd(cursor + (uint64_t(ids[i]) < 256 ? ids[i] : 0), 1);
    order[dst] = i;
    if (inverse) inverse[i] = dst;
  }
}

static __global__ void ApplyShared(BF* y, const int64_t* ids,
                                   const float* weights) {
  const int row = blockIdx.x / 16;
  const int i = blockIdx.x * 256 + threadIdx.x;
  y[i] = Conv::Cast<BF>(ids[row] == 0 ? Conv::Cast<float>(y[i]) * weights[row]
                                      : 0.f);
}

template <bool Gate, bool Shared = false, bool Plain = Shared>
static __global__ void Pack(const BF* input, const int* order, int k,
                            int8_t* out, float* scales, float limit) {
  constexpr int width = Gate ? 4096 : 256;
  constexpr int threads = 256;
  const int r = blockIdx.x, t = threadIdx.x;
  const BF* src =
      input + size_t(Gate ? order[r] / k : r) * (Gate ? width : 512);
  float values[width / threads];
  float peak = 1.e-10f;
#pragma unroll
  for (int j = 0; j < width / threads; ++j) {
    int i = t + j * threads;
    float a = Conv::Cast<float>(src[i]);
    if constexpr (!Gate) {
      a = Shared ? fminf(limit, a) : fmaxf(-limit, fminf(limit, a));
      float b = fmaxf(-limit, fminf(limit, Conv::Cast<float>(src[i + width])));
      a = a / (1.f + expf(-a));
      if constexpr (!Shared) a = Conv::Cast<float>(Conv::Cast<BF>(a));
      a = Conv::Cast<float>(Conv::Cast<BF>(a * b));
    }
    values[j] = a;
    peak = fmaxf(peak, fabsf(a));
  }
  __shared__ float maxima[8];
  for (int i = 16; i; i >>= 1)
    peak = fmaxf(peak, __shfl_down_sync(0xffffffffu, peak, i));
  if (!(t % 32)) maxima[t / 32] = peak;
  __syncthreads();
  peak = maxima[0];
  for (int i = 1; i < 8; ++i) peak = fmaxf(peak, maxima[i]);
  float scale = peak / 127.f;
  if (!t) scales[r] = scale;
#pragma unroll
  for (int j = 0; j < width / threads; ++j) {
    int i = t + j * threads;
    // cuInfer uses a 4 by 16 byte transpose in each 64-element activation
    // group.
    int dst = Plain ? i : i / 64 * 64 + i % 16 * 4 + (i / 16) % 4;
    out[size_t(r) * width + dst] =
        max(-127, min(127, __float2int_rn(values[j] / scale)));
  }
}

template <bool AddShared>
static __global__ void Sum(const BF* values, const int64_t* ids,
                           const float* weights, BF* out, int k, float scale) {
  const int row = blockIdx.x / 16;
  const int col = blockIdx.x % 16 * 256 + threadIdx.x;
  float sum = 0;
  for (int r = row * k; r < (row + 1) * k; ++r)
    if (uint64_t(ids[r]) < 256)
      sum += Conv::Cast<float>(Conv::Cast<BF>(
          Conv::Cast<float>(values[size_t(r) * 4096 + col]) * weights[r]));
  const int index = row * 4096 + col;
  const BF routed = Conv::Cast<BF>(sum * scale);
  if constexpr (AddShared)
    out[index] = Conv::Cast<BF>(Conv::Cast<float>(routed) +
                                Conv::Cast<float>(out[index]));
  else
    out[index] = routed;
}

// Load adjacent BF16 columns together, retaining the per-route BF16
// rounding, FP32 accumulation order and final shared-expert residual.
template <bool AddShared, int Width>
static __global__ void SumVector(const BF* values, const int64_t* ids,
                                 const float* weights, BF* out, float scale) {
  using Vec = std::conditional_t<Width == 8, uint4, uint2>;
  constexpr int stride = 4096 / Width;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = index / stride;
  float sums[Width] = {};
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const int route = row * 6 + i;
    if (uint64_t(ids[route]) < 256) {
      const auto chunk =
          reinterpret_cast<const Vec*>(values)[route * stride + index % stride];
      const auto* data = reinterpret_cast<const BF*>(&chunk);
      const float coefficient = weights[route];
#pragma unroll
      for (int j = 0; j < Width; ++j)
        sums[j] += Conv::Cast<float>(
            Conv::Cast<BF>(Conv::Cast<float>(data[j]) * coefficient));
    }
  }
  Vec result;
  if constexpr (AddShared) result = reinterpret_cast<Vec*>(out)[index];
  auto* elements = reinterpret_cast<BF*>(&result);
#pragma unroll
  for (int j = 0; j < Width; ++j) {
    const BF routed = Conv::Cast<BF>(sums[j] * scale);
    if constexpr (AddShared)
      elements[j] = Conv::Cast<BF>(Conv::Cast<float>(routed) +
                                   Conv::Cast<float>(elements[j]));
    else
      elements[j] = routed;
  }
  reinterpret_cast<Vec*>(out)[index] = result;
}

// The sorted routes all consume the same token activation. Quantize once
// and scatter the same byte vector to each of the six expert slots.
template <int Threads, bool Plain = true>
static __global__ void ExpandGate(const BF* input, const int* inverse,
                                  int8_t* out, float* scales) {
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  constexpr int width = 4096 / Threads;
  float values[width], peak = 1.e-10f;
#pragma unroll
  for (int i = 0; i < width; ++i) {
    values[i] = Conv::Cast<float>(input[row * 4096 + i * Threads + t]);
    peak = fmaxf(peak, fabsf(values[i]));
  }
  __shared__ float maxima[Threads / 32];
#pragma unroll
  for (int step = 16; step; step >>= 1)
    peak = fmaxf(peak, __shfl_down_sync(0xffffffffu, peak, step));
  if (t % 32 == 0) maxima[t / 32] = peak;
  __syncthreads();
  peak = maxima[0];
#pragma unroll
  for (int i = 1; i < Threads / 32; ++i) peak = fmaxf(peak, maxima[i]);
  const float scale = peak / 127.f;
  int8_t bytes[width];
#pragma unroll
  for (int i = 0; i < width; ++i)
    bytes[i] = max(-127, min(127, __float2int_rn(values[i] / scale)));
  // The grouped GEMV reads each 64-byte unit as a transposed
  // 4 x 16 matrix. All thread groups start on a 64-byte boundary.
  static_assert(Threads % 64 == 0);
  const int lane = Plain ? t : (t / 64) * 64 + (t % 16) * 4 + (t / 16) % 4;
  for (int e = 0; e < 6; ++e) {
    const int route = inverse[6 * row + e];
    if (t == 0) scales[route] = scale;
#pragma unroll
    for (int i = 0; i < width; ++i)
      out[route * 4096 + i * Threads + lane] = bytes[i];
  }
}

inline void Check(cuinferStatus_t s) {
  if (s) throw std::runtime_error(cuinferGetErrorString(s));
}

struct Group {
  // CUDA_R_4I in the CoreX quantized GEMM ABI.
  static constexpr auto int4 = static_cast<cudaDataType_t>(16);
  cuinferQuantGEMMHostParam host{};
  int n, k;
  bool nn = false;
  Group(int width, int depth) : n(width), k(depth) {
    cuinferCustomGemmHostParamInit(&host);
    host.type = 2;
    host.groupSize = -1;
    host.expertCount = 256;
    host.strideScaleA = n;
  }
  size_t bytes(int routes) const {
    size_t size = 0;
    Check(cuinferGetCustomGemmExWorkspaceWithParam(
        n, routes, k, nn ? CUINFER_OP_N : CUINFER_OP_T, CUINFER_OP_N, 1, int4,
        CUDA_R_8I, CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F, &host,
        CUINFER_BLAS_GEMM_CUSTOM_NONE, &size));
    if (routes >= 4096) {
      size_t prefill = 0;
      Check(cuinferGetCustomGemmWorkspace(
          nn ? CUINFER_OP_N : CUINFER_OP_T, CUINFER_OP_N, n, routes, k, int4,
          nn ? n : k, 1LL * n * k, CUDA_R_8I, k, 1LL * routes * k, CUDA_R_16BF,
          n, 1LL * routes * n, 1, CUDA_R_32F, CUDA_R_32F, &prefill));
      size = std::max(size, prefill);
    }
    return size;
  }
  void run(cuinferHandle_t handle, cudaStream_t stream, int routes,
           const void* w, const void* ws, const int8_t* x, const float* xs,
           const int* counts, const int* order, BF* y, void* scratch,
           const int* host_counts = nullptr) const {
    cuinferQuantGEMMDeviceParam dev{};
    cuinferCustomGemmDeviceParamInit(&dev);
    dev.scale = ws;
    dev.scaleEx = xs;
    dev.workspace = scratch;
    dev.nSize = counts;
    dev.sortedId = order;
    const float alpha = 18.f, beta = 0.f;
    if (host_counts) {
      auto params = host;
      params.nSize = host_counts;
      dev.nSize = nullptr;
      Check(cuinferCustomGemm(handle, stream, CUINFER_POINTER_MODE_HOST,
                              nn ? CUINFER_OP_N : CUINFER_OP_T, CUINFER_OP_N, n,
                              routes, k, &alpha, w, int4, nn ? n : k, n * k, x,
                              CUDA_R_8I, k, routes * k, &beta, y, CUDA_R_16BF,
                              n, routes * n, 1, CUDA_R_32F, CUDA_R_32F, &params,
                              &dev, CUINFER_BLAS_GEMM_CUSTOM_NONE));
      return;
    }
    Check(cuinferCustomGemmEx(handle, stream, CUINFER_POINTER_MODE_HOST,
                              nn ? CUINFER_OP_N : CUINFER_OP_T, CUINFER_OP_N, n,
                              routes, k, &alpha, w, int4, nn ? n : k, n * k, x,
                              CUDA_R_8I, k, routes * k, &beta, y, CUDA_R_16BF,
                              n, routes * n, 1, CUDA_R_32F, CUDA_R_32F, &host,
                              &dev, CUINFER_BLAS_GEMM_CUSTOM_NONE, scratch));
  }
};
}  // namespace infini::ops::v4_grouped
