#include <infini/ops/contracts/rms_norm_backward.h>
#include <infini/ops/source_provider.h>

#include "../../../common/primary_handle.h"
#include "../../../stream_context.h"

#include <climits>

namespace infini::ops::metax::rms_backward {
using Bits = unsigned short;

struct Matrix {
  int rows, width, pitch;
  const Bits *dy, *x, *w;
  const float *r;
  Bits *dx, *dw;
};

__device__ __forceinline__ float widen(Bits x) {
  return __uint_as_float(unsigned(x) << 16);
}

__device__ __forceinline__ Bits narrow(float x) {
  // Match gpu::rms including ties to even and the canonical BF16 NaN.
  const unsigned u = __float_as_uint(x);
  return (u & 0x7fffffffu) > 0x7f800000u ? Bits(0x7fc0u)
                                          : Bits((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template<int Threads>
__device__ __forceinline__ float row_sum(float v) {
  // Preserve the 32-lane tree and sequential FP32 sum of warp totals.
  __shared__ float sums[Threads / 32];
#pragma unroll
  for (int step = 16; step; step >>= 1)
    v += __shfl_xor_sync(~0ULL, v, step, 32);
  if (!(threadIdx.x & 31)) sums[threadIdx.x >> 5] = v;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int i = 0; i < Threads / 32; ++i) total += sums[i];
  return total;
}

// Fixed trip counts keep u and p live across the reduction without spilling
// a row or rereading the input. Partial rows use the same logical lanes.
template<int Threads, int Items, bool Full, bool Offset>
__global__ void input_gradient(Matrix a) {
  const int row = blockIdx.x;
  const int base = row * a.width;
  const float r = a.r[row];
  float u[Items], p[Items], dot = 0.f;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = threadIdx.x + i * Threads;
    if (!Full && col >= a.width) continue;
    const float g = widen(a.dy[base + col]);
    const float w = widen(a.w[col]);
    u[i] = widen(a.x[row * a.pitch + col]) * r;
    p[i] = Offset ? g * (1.f + w) : widen(narrow(g * w));
    dot += u[i] * p[i];
  }
  const float mean = row_sum<Threads>(dot) / a.width;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int col = threadIdx.x + i * Threads;
    if (Full || col < a.width)
      a.dx[base + col] = narrow(r * (p[i] - mean * u[i]));
  }
}

template<int Columns, bool Offset>
__global__ void weight_gradient(Matrix a) {
  // Widths up to 256 use 32 chains per column in the original kernel.
  // Wider rows use eight. Group two 32-column tiles in the same block.
  constexpr int lanes = Columns == 8 ? 32 : 8;
  const int t = threadIdx.x, lane = t / Columns;
  const int col = blockIdx.x * Columns + t % Columns;
  float total = 0.f;
  if (col < a.width) {
    // Eight loads expose independent memory operations even on short rows.
#pragma unroll 8
    for (int row = lane; row < a.rows; row += lanes) {
      const float u = widen(a.x[row * a.pitch + col]) * a.r[row];
      total += widen(a.dy[row * a.width + col]) * (Offset ? u : widen(narrow(u)));
    }
  }
  __shared__ float tile[Columns * lanes];
  tile[t] = total;
  __syncthreads();
  if constexpr (lanes == 8) {
    // One barrier suffices for text widths. Fold the eight independent
    // accumulators in the same 4, 2, 1 order as the generic reduction.
    if (!lane && col < a.width) {
      const float s0 = tile[t] + tile[t + 4 * Columns];
      const float s1 = tile[t + Columns] + tile[t + 5 * Columns];
      const float s2 = tile[t + 2 * Columns] + tile[t + 6 * Columns];
      const float s3 = tile[t + 3 * Columns] + tile[t + 7 * Columns];
      a.dw[col] = narrow((s0 + s2) + (s1 + s3));
    }
  } else {
#pragma unroll
    for (int step = 128; step >= Columns; step >>= 1) {
      if (t < step) tile[t] += tile[t + step];
      __syncthreads();
    }
    if (!lane && col < a.width) a.dw[col] = narrow(tile[t]);
  }
}

inline void check_launch() {
  const auto error = mcGetLastError();
  if (error != mcSuccess) throw std::runtime_error(mcGetErrorString(error));
}

struct Rows final : sdk::Implementation<contracts::RmsNormBackward> {
  const ContextIdentity owner = current_context();

  Rows() {
    if (!owner.context) throw std::invalid_argument("MetaX RMSNorm backward needs an active context");
  }

  Support binding_support(const Context &) const override {
    if (!(current_context() == owner))
      return Support::No("MetaX RMSNorm backward requires its preparing context");
    return Support::Yes();
  }

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    const auto rows = a.x.size(0), width = a.x.size(1);
    const auto pitch = a.x.stride(0);
    if (!owns_stream(ctx) || !rows || rows > 1024 || !width || width > 5120 ||
        a.x.stride(1) != 1 || pitch <= 0 || std::size_t(pitch) < width ||
        std::size_t(pitch) > INT_MAX / rows || !a.dy.IsContiguous() ||
        !a.w.IsContiguous() || !a.r.IsContiguous() || !a.dx.IsContiguous() ||
        (a.dw && !a.dw->IsContiguous()))
      return Support::No("MetaX RMSNorm backward requires bounded rows, dense gradients and an explicit stream");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    const auto read = [](const Tensor &t) { return static_cast<const Bits *>(t.data()); };
    const auto write = [&](const Tensor &t) { return const_cast<Bits *>(read(t)); };
    const Matrix a{int(args.x.size(0)), int(args.x.size(1)), int(args.x.stride(0)),
                   read(args.dy), read(args.x), read(args.w),
                   static_cast<const float *>(args.r.data()), write(args.dx),
                   args.dw ? write(*args.dw) : nullptr};
    const auto s = static_cast<mcStream_t>(ctx.stream);
    if (attrs.mode) launch<true>(a, s);
    else launch<false>(a, s);
  }

  template<bool Offset>
  static void launch(const Matrix &a, mcStream_t s) {
    check_launch();
    switch (a.width) {
    case 2560: input_gradient<512, 5, true, Offset><<<a.rows, 512, 0, s>>>(a); break;
    case 4096: input_gradient<512, 8, true, Offset><<<a.rows, 512, 0, s>>>(a); break;
    case 5120: input_gradient<512, 10, true, Offset><<<a.rows, 512, 0, s>>>(a); break;
    default:
      if (a.width <= 128) input_gradient<128, 1, false, Offset><<<a.rows, 128, 0, s>>>(a);
      else if (a.width <= 1024) input_gradient<256, 4, false, Offset><<<a.rows, 256, 0, s>>>(a);
      else input_gradient<512, 10, false, Offset><<<a.rows, 512, 0, s>>>(a);
    }
    check_launch();
    if (!a.dw) return;
    if (a.width <= 256) weight_gradient<8, Offset><<<(a.width + 7) / 8, 256, 0, s>>>(a);
    else weight_gradient<64, Offset><<<(a.width + 63) / 64, 512, 0, s>>>(a);
    check_launch();
  }
};
} // namespace infini::ops::metax::rms_backward

using infini::ops::metax::rms_backward::Rows;
INFINIOPS_IMPLEMENTATION(VARIANT, Rows)
