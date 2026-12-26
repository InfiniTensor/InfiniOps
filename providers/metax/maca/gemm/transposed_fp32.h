#pragma once

#include "submission.h"
#include <infini/ops/contracts/gemm.h>

#include <cstdint>
#include <cstring>

namespace infini::ops::metax::transposed_fp32 {
using Gemm = contracts::Gemm;
constexpr int heads = 8, tokens = 4096, width = 72;
constexpr int plane = tokens * width;
constexpr std::size_t bytes = heads * plane * sizeof(float);

inline bool eligible(const Gemm::Args &args, const Gemm::Attrs &attrs, int ordinal) {
  const auto &a = args.a, &b = args.b, &y = args.y;
  if (!attrs.full_fp32 || attrs.trans_b.value_or(0) || attrs.alpha.value_or(1.f) != 1.f ||
      y.ndim() != 3 || y.size(0) != heads || y.size(1) != tokens || y.size(2) != width ||
      !y.IsContiguous() || b.ndim() != 3 || b.size(1) != tokens || !b.IsContiguous() ||
      a.ndim() != 3 || a.stride(0) != tokens * tokens)
    return false;
  // Physical [heads, K, M], expressed as a view or with trans_a.
  const bool transpose = attrs.trans_a.value_or(0);
  if (a.stride(transpose ? 2 : 1) != 1 || a.stride(transpose ? 1 : 2) != tokens)
    return false;

  mcDeviceProp_t props{};
  int version = 0;
  return mcRuntimeGetVersion(&version) == mcSuccess && version == 3050 &&
         mcGetDeviceProperties(&props, ordinal) == mcSuccess &&
         std::strcmp(props.name, "MetaX C500") == 0;
}

// On this mcBLAS path the last NaN multiplicand wins, with A taking
// precedence at equal K in the original row-major submission. Swapping
// operands only changes the payload for a tie. Preserve arithmetic NaNs.
__device__ float original_nan(float value, const float *a, const float *b) {
#pragma unroll 1
  for (int k = tokens - 1; k >= 0; --k) {
    const float x = a[k * tokens], y = b[k * width];
    if (isnan(x) && isnan(y)) return __uint_as_float(__float_as_uint(x) | 0x00400000u);
    if (isnan(x) || isnan(y)) break;
  }
  return value;
}

// Each block exchanges 32 tokens by 24 features. The extra column keeps
// adjacent threads in distinct shared memory banks during the transpose.
__global__ void store_rows(const float *src, float *dst, const float *a, const float *b) {
  __shared__ float tile[24][33];
  const int t = threadIdx.x;
  const int base = blockIdx.z * plane;
  const int row = blockIdx.x * 32, col = blockIdx.y * 24;
#pragma unroll
  for (int i = t; i < 32 * 24; i += 192) {
    const int r = row + i % 32, c = col + i / 32;
    float value = src[base + c * tokens + r];
    if (isnan(value))
      value = original_nan(value, a + blockIdx.z * tokens * tokens + r, b + base + c);
    tile[i / 32][i % 32] = value;
  }
  __syncthreads();
#pragma unroll
  for (int i = t; i < 32 * 24; i += 192)
    dst[base + (row + i / 24) * width + col + i % 24] = tile[i % 24][i / 24];
}

inline bool submit(mcblasHandle_t handle, const Context &ctx, const Gemm::Args &args) {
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
      args.b.data(), MACA_R_32F, width, plane, &zero,
      temp, MACA_R_32F, tokens, plane, heads, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT),
      "submitting transposed FP32 GEMM");
  const dim3 grid(tokens / 32, width / 24, heads);
  auto *y = static_cast<float *>(const_cast<void *>(args.y.data()));
  store_rows<<<grid, 192, 0, static_cast<mcStream_t>(ctx.stream)>>>(
      temp, y, static_cast<const float *>(args.a.data()), static_cast<const float *>(args.b.data()));
  const auto status = mcGetLastError();
  if (status != mcSuccess)
    throw std::runtime_error(std::string("MetaX FP32 GEMM store failed: ") + mcGetErrorString(status));
  return true;
}
} // namespace infini::ops::metax::transposed_fp32
