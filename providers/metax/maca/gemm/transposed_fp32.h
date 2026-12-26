#pragma once

#include "submission.h"
#include <infini/ops/contracts/gemm.h>

#include <cstdint>
#include <cstring>

namespace infini::ops::metax::transposed_fp32 {
using Gemm = contracts::Gemm;
constexpr int tokens = 4096, width = 72;
constexpr int plane = tokens * width;
constexpr std::size_t workspace(int heads) {
  return heads * (plane * sizeof(float) + width * sizeof(int));
}

// NaN tie-breaking for the swapped BLAS operands was verified on this runtime.
inline bool validated_runtime(int ordinal) {
  mcDeviceProp_t props{};
  int version = 0;
  return mcRuntimeGetVersion(&version) == mcSuccess && version == 3050 &&
         mcGetDeviceProperties(&props, ordinal) == mcSuccess &&
         std::strcmp(props.name, "MetaX C500") == 0;
}

inline bool eligible(const Gemm::Args &args, const Gemm::Attrs &attrs, int ordinal) {
  const auto &a = args.a, &b = args.b, &y = args.y;
  if (!attrs.full_fp32 || attrs.trans_b.value_or(0) || attrs.alpha.value_or(1.f) != 1.f ||
      y.ndim() != 3 || y.size(1) != tokens || y.size(2) != width ||
      !y.IsContiguous() || b.ndim() != 3 || b.size(1) != tokens ||
      a.ndim() != 3 || a.stride(0) != tokens * tokens)
    return false;
  const auto heads = y.size(0);
  if (heads != 8 || !b.IsContiguous()) {
#ifdef INFINIOPS_METAX_INTERLEAVED_DV
    // Each head occupies a distinct width-element interval per token.
    // The full view is a dense permutation so numel bounds its byte span.
    if ((heads != 8 && heads != 16) || a.size(0) != heads || b.size(0) != heads ||
        a.size(1) != tokens || a.size(2) != tokens || b.size(2) != width ||
        a.dtype() != DataType::kFloat32 || b.dtype() != a.dtype() || y.dtype() != a.dtype() ||
        b.stride(0) != width ||
        b.stride(1) != heads * width || b.stride(2) != 1)
      return false;
#else
    return false;
#endif
  }
  // Physical [heads, K, M], expressed as a view or with trans_a.
  const bool transpose = attrs.trans_a.value_or(0);
  if (a.stride(transpose ? 2 : 1) != 1 || a.stride(transpose ? 1 : 2) != tokens)
    return false;

  return validated_runtime(ordinal);
}

// The row-major submission gives A priority when both multiplicands
// are NaNs at the same K. Only the final NaN in each B column can win.
// Index those positions once, including -1 for a finite column.
__global__ void last_nan(const float *b, int batch_stride, int ld, int *indices) {
  __shared__ int last[4];
  const int t = threadIdx.x, lane = t % 4, col = blockIdx.x * 4 + lane, head = blockIdx.y;
  if (t < 4) last[lane] = -1;
  __syncthreads();
  int k = -1;
#pragma unroll
  for (int i = t / 4; i < tokens; i += 256)
    if (isnan(b[head * batch_stride + i * ld + col])) k = i;
  if (k >= 0) atomicMax(&last[lane], k);
  __syncthreads();
  if (t < 4) indices[head * width + col] = last[lane];
}

// One block per row. Scan A only for an actual conflict, and share that
// scan across all 72 columns. Arithmetic NaNs and unrelated payloads stay
// untouched. The greatest K, if tied, supplies the quieted A payload.
__global__ void resolve_ties(const float *a, const int *indices, float *out) {
  __shared__ int last;
  const int t = threadIdx.x, row = blockIdx.x, head = blockIdx.y;
  a += head * tokens * tokens + row;
  const int k = t < width ? indices[head * width + t] : -1;
  const bool conflict = k >= 0 && isnan(a[k * tokens]);
  if (!__syncthreads_or(conflict)) return;
  if (!t) last = -1;
  __syncthreads();
  if (conflict) atomicMax(&last, k);
  __syncthreads();
  const int tie = last;
  __syncthreads();
  int later = -1;
#pragma unroll 8
  for (int i = tie + 1 + t; i < tokens; i += 128)
    if (isnan(a[i * tokens])) later = i;
  if (later >= 0) atomicMax(&last, later);
  __syncthreads();
  if (k == tie && last == tie)
    out[head * plane + t * tokens + row] = __uint_as_float(__float_as_uint(a[k * tokens]) | 0x00400000u);
}

// Each block exchanges 32 tokens by 24 features. The extra column keeps
// adjacent threads in distinct shared memory banks during the transpose.
__global__ void store_rows(const float *src, float *dst) {
  __shared__ float tile[24][33];
  const int t = threadIdx.x;
  const int base = blockIdx.z * plane;
  const int row = blockIdx.x * 32, col = blockIdx.y * 24;
#pragma unroll
  for (int i = t; i < 32 * 24; i += 192)
    tile[i / 32][i % 32] = src[base + (col + i / 32) * tokens + row + i % 32];
  __syncthreads();
#pragma unroll
  for (int i = t; i < 32 * 24; i += 192)
    dst[base + (row + i / 24) * width + col + i % 24] = tile[i % 24][i / 24];
}

inline bool submit(mcblasHandle_t handle, const Context &ctx, const Gemm::Args &args) {
  const int heads = args.y.size(0);
  const auto bytes = workspace(heads);
  const auto scratch = reinterpret_cast<std::uintptr_t>(ctx.workspace);
  if (!scratch || ctx.workspace_size_in_bytes < bytes)
    throw std::invalid_argument("MetaX transposed FP32 GEMM requires output workspace");
  auto addresses = scratch;
  for (const auto *t : {&args.a, &args.b, &args.y}) {
    const auto addr = reinterpret_cast<std::uintptr_t>(t->data());
    if (addr <= scratch ? scratch - addr < t->numel() * sizeof(float) : addr - scratch < bytes)
      throw std::invalid_argument("MetaX transposed FP32 GEMM workspace overlaps a tensor");
    addresses |= addr;
  }
  // A cached plan can be rebound to a less aligned view.
  if (addresses % 16) return false;
  int version = 0;
  check_gemm_status(mcblasGetVersion(handle, &version), "checking transposed GEMM version");
  if (version != 10) return false;

  // Keep one full-K pedantic FP32 reduction. Column-major output lets
  // mcBLAS use the long axis as M without packing either input.
  const float one = 1.f, zero = 0.f;
  auto *temp = static_cast<float *>(ctx.workspace);
  check_gemm_status(mcblasGemmStridedBatchedEx(
      handle, MCBLAS_OP_N, MCBLAS_OP_T, tokens, width, tokens, &one,
      args.a.data(), MACA_R_32F, tokens, tokens * tokens,
      args.b.data(), MACA_R_32F, args.b.stride(1), args.b.stride(0), &zero,
      temp, MACA_R_32F, tokens, plane, heads, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT),
      "submitting transposed FP32 GEMM");
  const auto stream = static_cast<mcStream_t>(ctx.stream);
  const auto check_launch = [stream] {
    const auto status = mcGetLastError();
    if (status != mcSuccess) {
      mcStreamSynchronize(stream);
      throw std::runtime_error(std::string("MetaX FP32 GEMM launch failed: ") + mcGetErrorString(status));
    }
  };
  auto *indices = reinterpret_cast<int *>(temp + heads * plane);
  last_nan<<<dim3(width / 4, heads), 1024, 0, stream>>>(
      static_cast<const float *>(args.b.data()), args.b.stride(0), args.b.stride(1), indices);
  check_launch();
  resolve_ties<<<dim3(tokens, heads), 128, 0, stream>>>(
      static_cast<const float *>(args.a.data()), indices, temp);
  check_launch();
  const dim3 grid(tokens / 32, width / 24, heads);
  auto *y = static_cast<float *>(const_cast<void *>(args.y.data()));
  store_rows<<<grid, 192, 0, stream>>>(temp, y);
  check_launch();
  return true;
}
} // namespace infini::ops::metax::transposed_fp32
