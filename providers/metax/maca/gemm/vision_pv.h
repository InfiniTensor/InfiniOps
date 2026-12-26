#pragma once

#include "submission.h"

#include <cstdint>
#include <limits>

namespace infini::ops::metax::vision_pv {
constexpr int heads = 16, tokens = 4096, width = 72;
constexpr int elements = heads * tokens * width;
constexpr std::size_t bytes = elements * sizeof(float);

inline bool matches(const contracts::Gemm::Args &args, const contracts::Gemm::Attrs &attrs) {
  const auto &p = args.a, &v = args.b, &y = args.y;
  return attrs.full_fp32 && attrs.alpha.value_or(1.f) == 1.f &&
         !attrs.trans_a.value_or(0) && !attrs.trans_b.value_or(0) &&
         p.dtype() == DataType::kFloat32 && v.dtype() == p.dtype() && y.dtype() == p.dtype() &&
         p.ndim() == 3 && v.ndim() == 3 && y.ndim() == 3 &&
         p.size(0) == heads && p.size(1) == tokens && p.size(2) == tokens && p.IsContiguous() &&
         v.size(0) == heads && v.size(1) == tokens && v.size(2) == width &&
         v.stride(0) == width && v.stride(1) == heads * width && v.stride(2) == 1 &&
         y.size(0) == heads && y.size(1) == tokens && y.size(2) == width && y.IsContiguous();
}

// Transpose each head between token-major and channel-major storage.
// The input V interleaves heads, while the output is dense by head.
template<bool Pack>
__global__ void transpose(const float *src, float *dst, const float *p, const float *v) {
  __shared__ float tile[32][33];
  const int h = blockIdx.z, t = 32 * blockIdx.y, c = 32 * blockIdx.x;
  const int x = threadIdx.x;
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int r = threadIdx.y + i;
    if constexpr (Pack) {
      if (c + x < width) tile[r][x] = src[((t + r) * heads + h) * width + c + x];
    } else {
      if (c + r < width) tile[r][x] = src[(h * width + c + r) * tokens + t + x];
    }
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 32; i += 8) {
    const int r = threadIdx.y + i;
    if constexpr (Pack) {
      if (c + r < width) dst[(h * width + c + r) * tokens + t + x] = tile[x][r];
    } else {
      if (c + x < width) {
        const int row = h * tokens + t + r;
        float out = tile[x][r];
        // In the dense C500 FP32 dot the last NaN-bearing K wins,
        // with P taking priority over V at a tie. Only a tie can change
        // the payload on changing the BLAS layout. Keep the vendor result
        // for arithmetic NaNs and all other cases.
        if (isnan(out)) {
          for (int k = tokens - 1; k >= 0; --k) {
            const float a = p[row * tokens + k];
            const float b = v[(k * heads + h) * width + c + x];
            if (isnan(a) && isnan(b))
              out = __uint_as_float(__float_as_uint(a) | 0x00400000u);
            if (isnan(a) || isnan(b)) break;
          }
        }
        dst[row * width + c + x] = out;
      }
    }
  }
}

inline void run(mcblasHandle_t handle, const Context &ctx, const contracts::Gemm::Args &args) {
  const auto base = reinterpret_cast<std::uintptr_t>(ctx.workspace);
  constexpr auto limit = std::numeric_limits<std::uintptr_t>::max();
  if (!base || base % alignof(float) || ctx.workspace_size_in_bytes < bytes || base > limit - bytes)
    throw std::invalid_argument("MetaX vision PV requires aligned workspace");
  // All three accepted views are permutations of dense storage.
  for (auto *tensor : {&args.a, &args.b, &args.y}) {
    const auto begin = reinterpret_cast<std::uintptr_t>(tensor->data());
    const auto size = tensor->numel() * sizeof(float);
    if (begin > limit - size || (base < begin + size && begin < base + bytes))
      throw std::invalid_argument("MetaX vision PV workspace overlaps tensor");
  }
  // The output is disjoint from P and V and overwritten by the last
  // transpose. Borrow it for packed V until mcBLAS consumes it on this stream.
  auto *v = static_cast<float *>(const_cast<void *>(args.y.data()));
  auto *product = static_cast<float *>(ctx.workspace);
  const auto stream = static_cast<mcStream_t>(ctx.stream);
  const dim3 grid((width + 31) / 32, tokens / 32, heads), block(32, 8);
  const auto check = [] {
    const auto status = mcGetLastError();
    if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  };
  check();
  transpose<true><<<grid, block, 0, stream>>>(static_cast<const float *>(args.b.data()), v, nullptr, nullptr);
  check();
  // Compute P * V in column-major storage using the plan's pedantic mode.
  const float one = 1.f, zero = 0.f;
  check_gemm_status(mcblasGemmStridedBatchedEx(
      handle, MCBLAS_OP_T, MCBLAS_OP_N, tokens, width, tokens, &one,
      args.a.data(), MACA_R_32F, tokens, tokens * tokens,
      v, MACA_R_32F, tokens, tokens * width, &zero,
      product, MACA_R_32F, tokens, tokens * width, heads,
      MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT), "submitting vision PV");
  transpose<false><<<grid, block, 0, stream>>>(
      product, v, static_cast<const float *>(args.a.data()), static_cast<const float *>(args.b.data()));
  check();
}
} // namespace infini::ops::metax::vision_pv
