#include <common/hpcc_bfloat16.h>
#include <hcblas/hcblas.h>

#include "kernel.h"
#include "native/cuda/mars/ops/compact_bf16_weight/decode.cuh"
#include "native/cuda/mars/ops/flash_attn_workspace.h"

namespace infini::ops {
namespace blocked_dense {
using B = __hpcc_bfloat16;
using Vec = int __attribute__((ext_vector_type(4)));
using Acc = float __attribute__((ext_vector_type(4)));

__global__ void res(const B* input, B* residual, const B* weight, B* output,
                    float eps) {
  constexpr int count = 8, width = 8192, warps = 32;
  __shared__ float partial[warps];
  int t = threadIdx.x;
  const int offset = blockIdx.x * 1024 + t;
  alignas(16) B a[count], b[count], w[count];
  *reinterpret_cast<Vec*>(a) = reinterpret_cast<const Vec*>(input)[offset];
  *reinterpret_cast<Vec*>(b) = reinterpret_cast<const Vec*>(residual)[offset];
  *reinterpret_cast<Vec*>(w) = reinterpret_cast<const Vec*>(weight)[t];
  float ss = 0;
#pragma unroll
  for (int i = 0; i < count; i++) {
    b[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    float x = __bfloat162float(b[i]);
    ss += x * x;
  }
  reinterpret_cast<Vec*>(residual)[offset] = *reinterpret_cast<Vec*>(b);
#pragma unroll
  for (int j = 16; j > 0; j >>= 1)
    ss += __shfl_xor_sync(0xffffffffu, ss, j, 32);
  if (!(t & 31)) partial[t / 32] = ss;
  __syncthreads();
  float sum = 0;
#pragma unroll
  for (int j = 0; j < warps; ++j) sum += partial[j];
  float scale = rsqrtf(sum * (1.f / width) + eps);
#pragma unroll
  for (int i = 0; i < count; ++i)
    a[i] = __float2bfloat16(__bfloat162float(b[i]) * scale *
                            __bfloat162float(w[i]));
  reinterpret_cast<Vec*>(output)[t * gridDim.x + blockIdx.x] =
      *reinterpret_cast<Vec*>(a);
}

__global__ void swiglu(const B* input, B* output) {
  int t = threadIdx.x + 128 * blockIdx.x;
  if (t >= 464) return;
  int row = blockIdx.y;
  alignas(16) B a[8], b[8];
  *reinterpret_cast<Vec*>(a) =
      reinterpret_cast<const Vec*>(input)[row * 928 + t];
  *reinterpret_cast<Vec*>(b) =
      reinterpret_cast<const Vec*>(input)[row * 928 + 464 + t];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    float v = __bfloat162float(a[j]);
    float sig = __frcp_rn(__fadd_rn(1.f, __expf(-v)));
    a[j] =
        __float2bfloat16(__fmul_rn(__fmul_rn(v, sig), __bfloat162float(b[j])));
  }
  reinterpret_cast<Vec*>(output)[t * gridDim.y + row] =
      *reinterpret_cast<Vec*>(a);
}

// One MMA processes a 16-channel stripe. Compact loads span all
// four quarters of K. Raw weights use a single 32-channel tile.
template <int Waves, bool Packed, bool Rotate, bool Compact = false,
          int Rows = 0, int Splits = 1, int Groups = 1>
__global__ void projection(int m, int n, int k, const B* __restrict__ x,
                           const Vec* __restrict__ w, B* __restrict__ y,
                           Acc* partial = nullptr) {
  if constexpr (Rows) m = Rows;
  int t = threadIdx.x, l = t & 15, r = (t >> 4) & 3, wave = t >> 6,
      j = blockIdx.x * 16 * Groups, lane = t % 64;
  const auto* a = reinterpret_cast<const Vec*>(x);
  constexpr int quarters = Compact ? 4 : 1;
  const int limit = k / (32 * quarters);
  Acc acc[Groups] = {};
  auto consume = [&](int i) {
    int tile = Rotate ? ((i + blockIdx.x * 3) & (limit - 1)) : i;
    const int row = Rows ? (l & (Rows - 1)) : l < m ? l : 0;
    Vec v[quarters];
#pragma unroll
    for (int d = 0; d < quarters; d++) {
      int col = (tile + d * limit) * 4 + r;
      v[d] = a[Packed ? col * m + row : row * (k / 8) + col];
    }
#pragma unroll
    for (int g = 0; g < Groups; g++) {
      int p = tile * n * 4 + j * 4 + g * 64 + lane;
      Vec z[quarters];
      if constexpr (Compact)
        compact_bf16::decode(w, n * k / 8, p, z);
      else
        z[0] = w[p];
#pragma unroll
      for (int d = 0; d < quarters; d++) {
        acc[g] = __builtin_htc_mma_16x16x16bf16(z[d].xy, v[d].xy, acc[g]);
        acc[g] = __builtin_htc_mma_16x16x16bf16(z[d].zw, v[d].zw, acc[g]);
      }
    }
  };
  const int steps = limit / (Waves * Splits);
  const int first = blockIdx.y * steps * Waves + wave;
  constexpr int unroll = Compact ? 1 : 4;
#pragma unroll unroll
  for (int it = 0; it < steps; it++) consume(it * Waves + first);
  const int last = steps * Waves * Splits + blockIdx.y * Waves + wave;
  if (last < limit) consume(last);
  __shared__ Acc sums[Waves][Groups][64];
#pragma unroll
  for (int g = 0; g < Groups; g++) sums[wave][g][lane] = acc[g];
  __syncthreads();
  if (!wave && l < m) {
#pragma unroll
    for (int g = 0; g < Groups; g++) {
#pragma unroll
      for (int i = 1; i < Waves; i++) acc[g] += sums[i][g][lane];
      const int pos = l * n + j + g * 16 + 4 * r;
      if constexpr (Splits == 1) {
#pragma unroll
        for (int i = 0; i < 4; i++) y[pos + i] = __float2bfloat16(acc[g][i]);
      } else
        partial[(blockIdx.y * m * n + pos) / 4] = acc[g];
    }
  }
}

template <int Splits>
__global__ void merge(const Acc* partial, int stride, B* y) {
  int i = blockIdx.x * 128 + threadIdx.x;
  if (i >= stride) return;
  Acc a = partial[i];
#pragma unroll
  for (int s = 1; s < Splits; s++) a += partial[i + s * stride];
#pragma unroll
  for (int d = 0; d < 4; d++) y[i * 4 + d] = __float2bfloat16(a[d]);
}

// Preserve both intermediate BF16 roundings of merge + SwiGLU. Each
// lane writes one full vector in the layout used by down projection.
template <int Rows, int Parts>
__global__ void merge_swiglu(const Acc* __restrict__ partial,
                             Vec* __restrict__ y) {
  int col = blockIdx.x * 128 + threadIdx.x, row = blockIdx.y;
  if (col >= 464) return;
  constexpr int stride = Rows * 1856;
  int start = row * 1856 + col * 2;
  alignas(16) B output[8];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    Acc gate = partial[start + h], up = partial[start + h + 928];
#pragma unroll
    for (int p = 1; p < Parts; p++) {
      gate += partial[p * stride + start + h];
      up += partial[p * stride + start + h + 928];
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float g = __bfloat162float(__float2bfloat16(gate[i]));
      float u = __bfloat162float(__float2bfloat16(up[i]));
      float sig = __frcp_rn(__fadd_rn(1.f, __expf(-g)));
      output[4 * h + i] = __float2bfloat16(__fmul_rn(__fmul_rn(g, sig), u));
    }
  }
  y[col * Rows + row] = *reinterpret_cast<Vec*>(output);
}

template <int Rows>
__global__ void transpose_input(const Vec* x, Vec* a) {
  int t = blockIdx.x * 256 + threadIdx.x;
  a[(t % 1024) * Rows + t / 1024] = x[t];
}

// At K=8192 the first layer can use the same tiled input layout without
// adding a residual. A split gate projection rounds only after reduction.
template <int Rows>
void run_tiled(int n, const B* x, B* a, const Vec* w, B* y, bool normalized,
               bool activate, hcStream_t s) {
  if (!normalized)
    transpose_input<Rows><<<Rows * 4, 256, 0, s>>>(
        reinterpret_cast<const Vec*>(x), reinterpret_cast<Vec*>(a));
  if (n == 3072) {
    projection<12, true, false, true, Rows, 1, 2>
        <<<n / 32, 768, 0, s>>>(Rows, n, 8192, a, w, y);
  } else {
    constexpr int parts = 2;
    constexpr int waves = 8;
    auto* sums = reinterpret_cast<Acc*>(a + Rows * 8192);
    projection<waves, true, false, true, Rows, parts>
        <<<dim3(n / 16, parts), waves * 64, 0, s>>>(Rows, n, 8192, a, w, y,
                                                    sums);
    if (activate)
      merge_swiglu<Rows, parts>
          <<<dim3(4, Rows), 128, 0, s>>>(sums, reinterpret_cast<Vec*>(y));
    else
      merge<parts>
          <<<(Rows * n / 4 + 127) / 128, 128, 0, s>>>(sums, Rows * n / 4, y);
  }
}

template <bool Compact>
__global__ void unpack(int n, int k, const Vec* src, Vec* dst) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  int row = p / 64 % (n / 16) * 16 + p % 16;
  int col = p / (n * 4) * 4 + p / 16 % 4;
  if constexpr (Compact) {
    Vec z[4];
    compact_bf16::decode(src, n * k / 8, p, z);
#pragma unroll
    for (int d = 0; d < 4; d++) dst[row * (k / 8) + col + d * (k / 32)] = z[d];
  } else
    dst[row * (k / 8) + col] = src[p];
}

template <bool Packed>
void run_compact(int m, int n, int k, const B* x, const Vec* w, B* y,
                 hcStream_t s) {
  if (m == 16)
    projection<12, Packed, false, true, 16>
        <<<n / 16, 768, 0, s>>>(m, n, k, x, w, y);
  else if (m == 4)
    projection<12, Packed, false, true, 4>
        <<<n / 16, 768, 0, s>>>(m, n, k, x, w, y);
  else
    projection<8, Packed, false, true><<<n / 16, 512, 0, s>>>(m, n, k, x, w, y);
}
struct Handle {
  hcblasHandle_t h{};
  Handle() {
    if (hcblasCreate(&h) != HCBLAS_STATUS_SUCCESS)
      throw std::runtime_error("hcBLAS handle creation failed");
  }
  ~Handle() { hcblasDestroy(h); }
};
}  // namespace blocked_dense
void Operator<BlockedBf16Linear, Device::Type::kMars>::operator()(
    const Tensor input, const Tensor weight,
    const std::optional<Tensor> residual, const std::optional<Tensor> norm,
    const float eps, Tensor out) const {
  using namespace blocked_dense;
  const int m = input.size(input.ndim() == 3 ? 1 : 0), k = weight.size(0) * 32,
            n = weight.size(1) * 16;
  const B* x = static_cast<const B*>(input.data());
  const auto* w = static_cast<const Vec*>(weight.data());
  auto* y = static_cast<B*>(out.data());
  auto s = static_cast<hcStream_t>(stream_);
  mars_flash_attn::DeviceScope scope(input.device().index());
  std::optional<mars_flash_attn::LseWorkspace> workspace;
  if (workspace_size_in_bytes())
    workspace.emplace(workspace_, workspace_size_in_bytes_,
                      workspace_size_in_bytes(), s);
  const bool compact = weight.size(4) == 7;
  if (m > 16) {
    // Only the temporary for the current projection lives on the stream.
    auto* raw = static_cast<Vec*>(workspace->data());
    if (compact)
      unpack<true><<<n * k / 8192, 256, 0, s>>>(n, k, w, raw);
    else
      unpack<false><<<n * k / 2048, 256, 0, s>>>(n, k, w, raw);
    thread_local blocked_dense::Handle handle;
    const float alpha = 1.f, beta = 0.f;
    if (hcblasSetStream(handle.h, s) != HCBLAS_STATUS_SUCCESS ||
        hcblasGemmStridedBatchedEx(
            handle.h, HCBLAS_OP_T, HCBLAS_OP_N, n, m, k, &alpha, raw,
            HPCC_R_16BF, k, n * k, x, HPCC_R_16BF, k, k * m, &beta, y,
            HPCC_R_16BF, n, n * m, 1, HCBLAS_COMPUTE_32F,
            HCBLAS_GEMM_DEFAULT) != HCBLAS_STATUS_SUCCESS)
      throw std::runtime_error("Mars BF16 prefill GEMM failed");
  } else if (compact && (m == 4 || m == 16) && k == 8192) {
    auto* a = static_cast<B*>(workspace->data());
    if (residual)
      res<<<m, 1024, 0, s>>>(x, static_cast<B*>(Tensor(*residual).data()),
                             static_cast<const B*>(norm->data()), a, eps);
    if (m == 4)
      run_tiled<4>(n, x, a, w, y, residual.has_value(), out.ndim() == 3, s);
    else
      run_tiled<16>(n, x, a, w, y, residual.has_value(), out.ndim() == 3, s);
  } else if (residual) {
    auto* a = static_cast<B*>(workspace->data());
    res<<<m, 1024, 0, s>>>(x, static_cast<B*>(Tensor(*residual).data()),
                           static_cast<const B*>(norm->data()), a, eps);
    if (compact)
      run_compact<true>(m, n, k, a, w, y, s);
    else if (n == 3072)
      projection<8, true, true><<<n / 16, 512, 0, s>>>(m, n, k, a, w, y);
    else
      projection<4, true, true><<<n / 16, 256, 0, s>>>(m, n, k, a, w, y);
  } else if (input.ndim() == 3) {
    if (compact)
      run_compact<true>(m, n, k, x, w, y, s);
    else
      projection<16, true, false><<<n / 16, 1024, 0, s>>>(m, n, k, x, w, y);
  } else if (input.size(1) == 2 * k) {
    auto* a = static_cast<B*>(workspace->data());
    swiglu<<<dim3(4, m), 128, 0, s>>>(x, a);
    if (compact)
      run_compact<true>(m, n, k, a, w, y, s);
    else
      projection<16, true, false><<<n / 16, 1024, 0, s>>>(m, n, k, a, w, y);
  } else if (compact)
    run_compact<false>(m, n, k, x, w, y, s);
  else if (k == 3712)
    projection<16, false, false><<<n / 16, 1024, 0, s>>>(m, n, k, x, w, y);
  else if (k == 1024)
    projection<4, false, true><<<n / 16, 256, 0, s>>>(m, n, k, x, w, y);
  else
    projection<8, false, true><<<n / 16, 512, 0, s>>>(m, n, k, x, w, y);
  if (hcGetLastError() != hcSuccess)
    throw std::runtime_error("Mars BF16 blocked projection failed");
}
}  // namespace infini::ops
