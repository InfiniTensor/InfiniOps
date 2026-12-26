#pragma once

#include <cuda_bf16.h>

#if defined(__CUDA_ARCH__) && !defined(__gfx936__)
#error "Vision projection requires the DTK gfx936 device frontend"
#endif

namespace {
// DTK 26.04 on gfx936. Only compact transposed vision weights have
// qualified reductions. Check addresses again when a plan is rebound.
struct VisionProjection final : sdk::Implementation<Contract> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    const auto n = a.out.size(1), k = a.input.size(1);
    const auto m = a.out.size(0);
    bool qualified = m == 1025 && ((k == 1024 && (n == 1024 || n == 4096)) ||
                                   (k == 4096 && n == 1024));
#ifdef INFINIOPS_ADDMM_SQUARE
    qualified |= n == k && ((k == 1152 && (m == 4096 || m == 2048)) ||
                            (k == 4096 && m == 256) || (k == 1024 && m == 1024));
#endif
    if (a.out.dtype() != DataType::kBFloat16 || v.alpha != 1.f || v.beta != 1.f ||
        v.full_fp32 || !qualified ||
        a.input.stride(0) != k || a.input.stride(1) != 1 ||
        a.other.stride(0) != 1 || a.other.stride(1) != k ||
        a.out.stride(0) != n || a.out.stride(1) != 1 ||
        a.bias.ndim() != 1 || a.bias.size(0) != n || a.bias.stride(0) != 1)
      return Support::No("expected compact BF16 vision projection with row bias");
    for (const auto *t : {&a.input, &a.other, &a.bias, &a.out})
      if (reinterpret_cast<std::uintptr_t>(t->data()) % 16)
        return Support::No("vision projection requires aligned bindings");
    // Addmm allows read/read aliases. Keep those on the original path.
    // All layouts above are dense, so byte distances cover their full spans.
    const auto overlaps = [](const Tensor &x, const Tensor &y) {
      const auto p = reinterpret_cast<std::uintptr_t>(x.data());
      const auto q = reinterpret_cast<std::uintptr_t>(y.data());
      return p <= q ? q - p < x.numel() * sizeof(__nv_bfloat16)
                    : p - q < y.numel() * sizeof(__nv_bfloat16);
    };
    if (overlaps(a.input, a.other) || overlaps(a.input, a.bias) || overlaps(a.other, a.bias))
      return Support::No("vision projection requires disjoint inputs");
    int current = -1, owner = -1;
    cudaDeviceProp props{};
    if (ctx.device.type() != device || cudaGetDevice(&current) != cudaSuccess ||
        current < 0 || current != ctx.device.index() ||
        (ctx.stream && (hipStreamGetDevice(ctx.stream, &owner) || owner != current)) ||
        cudaGetDeviceProperties(&props, current) != cudaSuccess)
      return Support::No("vision projection requires its owning device and stream");
    const auto *arch = std::strstr(props.name, "gfx936");
    if (props.warpSize != 64 || props.sharedMemPerBlock < 32768 ||
        props.maxThreadsPerBlock < 256 || !arch || (arch[6] != ':' && arch[6] != '\0'))
      return Support::No("vision projection requires gfx936");
    return Support::Yes();
  }

  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Args &a, const Attrs &) override;
};

using Pack = short __attribute__((ext_vector_type(8)));
using Acc = float __attribute__((ext_vector_type(4)));

// Each step consumes 32 consecutive K elements, low halves then high.
// DTK accumulates up in one group. Square/down cycle through four groups
// at 64/32 elements per group and combine them as (0 + 1) + (2 + 3).
template <int K, int N, int Groups, int Span>
__global__ void vision_project(const Pack *x, const Pack *w, const __nv_bfloat16 *bias,
                               __nv_bfloat16 *out) {
#ifdef __gfx936__
  static_assert((Groups == 1 || Groups == 4) && K % 128 == 0 && Span > 0);
  static_assert(sizeof(Pack) == 16 && alignof(Pack) == 16 && N % 64 == 0);
  const int row = blockIdx.x * 64 + (threadIdx.x / 64 % 2) * 32;
  const int col = blockIdx.y * 64 + (threadIdx.x / 128) * 32;
  const int lane = threadIdx.x % 16;
  const int group = threadIdx.x % 64 / 16;
  Acc sums[Groups][2][2] = {};
  // Each thread stages four aligned 16-byte vectors from each operand.
  // Rotate adjacent LDS rows with XOR. Reuse each panel across four waves.
  __shared__ Pack a[64][16], b_tile[64][16];
  const int r0 = threadIdx.x / 16;
  Pack ax[4], bw[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const int r = r0 + 16 * p;
    ax[p] = x[(blockIdx.x * 64 + r) * (K / 8) + lane];
    bw[p] = w[(blockIdx.y * 64 + r) * (K / 8) + lane];
  }
#pragma unroll 2
  for (int base = 0; base < K / 8; base += 16) {
    __syncthreads();
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      a[r0 + p * 16][lane ^ r0] = ax[p];
      b_tile[r0 + p * 16][lane ^ r0] = bw[p];
    }
    __syncthreads();
    if (base + 16 < K / 8) {
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r = r0 + 16 * p;
        ax[p] = x[(blockIdx.x * 64 + r) * (K / 8) + base + 16 + lane];
        bw[p] = w[(blockIdx.y * 64 + r) * (K / 8) + base + 16 + lane];
      }
    }
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int pos = (4 * t + group) ^ lane;
      const int p = ((base / 4 + t) / Span) % Groups;
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          auto u = a[row % 64 + i * 16 + lane][pos];
          auto v = b_tile[col % 64 + j * 16 + lane][pos];
          auto &d = sums[p][i][j];
          d = __builtin_amdgcn_mmac_f32_16x16x16bf16(v.lo, u.lo, d);
          d = __builtin_amdgcn_mmac_f32_16x16x16bf16(v.hi, u.hi, d);
        }
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      auto dot = sums[0][i][j];
      if constexpr (Groups == 4)
        dot = (dot + sums[1][i][j]) + (sums[2][i][j] + sums[3][i][j]);
      const int c = col + lane + 16 * j;
      const float b = __bfloat162float(bias[c]);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const int r = row + i * 16 + group + 4 * t;
        const auto product = __float2bfloat16_rn(dot[t]);
        out[r * N + c] = __float2bfloat16_rn(__bfloat162float(product) + b);
      }
    }
#endif
}

__global__ void bias_last_row(__nv_bfloat16 *y, const __nv_bfloat16 *bias) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  y[i] = __float2bfloat16_rn(__bfloat162float(y[i]) + __bfloat162float(bias[i]));
}

void VisionProjection::execute(const Context &ctx, const Args &a, const Attrs &) {
  const auto *x = static_cast<const Pack *>(a.input.data());
  const auto *w = static_cast<const Pack *>(a.other.data());
  const auto *b = static_cast<const __nv_bfloat16 *>(a.bias.data());
  auto *y = static_cast<__nv_bfloat16 *>(const_cast<void *>(a.out.data()));
#ifdef INFINIOPS_ADDMM_SQUARE
  // Full tiles have no last-row BLAS dependency. Match the grouping of
  // the original 64-column DTK submissions, including a partial final
  // group cycle for K=1152. Round the product before adding the bias.
  if (a.out.size(0) != 1025) {
    const dim3 tiles(a.out.size(0) / 64, a.out.size(1) / 64);
    const auto queue = static_cast<cudaStream_t>(ctx.stream);
    if (a.input.size(1) == 4096)
      vision_project<4096, 4096, 1, 1><<<tiles, 256, 0, queue>>>(x, w, b, y);
    else if (a.input.size(1) == 1152)
      vision_project<1152, 1152, 4, 2><<<tiles, 256, 0, queue>>>(x, w, b, y);
    else
      vision_project<1024, 1024, 4, 2><<<tiles, 256, 0, queue>>>(x, w, b, y);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("launching square Addmm: ") + cudaGetErrorString(status));
    return;
  }
#endif
  static thread_local hygon::GemmHandlePool<Blas> handles;
  const auto handle = handles.get(ctx.device.index());
  const dim3 grid(16, a.out.size(1) / 64);
  const auto stream = static_cast<cudaStream_t>(ctx.stream);
  hygon::GemmSubmission::bind_stream(handle, stream);
  if (a.out.size(1) == 4096)
    vision_project<1024, 4096, 1, 1><<<grid, 256, 0, stream>>>(x, w, b, y);
  else if (a.input.size(1) == 4096)
    vision_project<4096, 1024, 4, 1><<<grid, 256, 0, stream>>>(x, w, b, y);
  else
    vision_project<1024, 1024, 4, 2><<<grid, 256, 0, stream>>>(x, w, b, y);
  const auto error = cudaGetLastError();
  if (error != cudaSuccess)
    throw std::runtime_error(std::string("launching vision projection: ") + cudaGetErrorString(error));

  // The original last BLAS column can select a different reduction.
  // Keep its exact one-row submission and round before adding the bias.
  const auto k = a.input.size(1), n = a.out.size(1);
  auto *last = y + 1024 * n;
  Tensor lhs(const_cast<Pack *>(x) + 1024 * (k / 8), {1, k}, a.input.dtype(), ctx.device);
  Tensor dst(last, {1, n}, a.out.dtype(), ctx.device);
  hygon::GemmSubmission(lhs, a.other, dst, false).run(handle, lhs, a.other, dst, 0, 0, 1.f, 0.f);
  bias_last_row<<<n / 256, 256, 0, stream>>>(last, b);
  const auto tail_error = cudaGetLastError();
  if (tail_error != cudaSuccess)
    throw std::runtime_error(std::string("launching vision bias: ") + cudaGetErrorString(tail_error));
}
} // namespace
