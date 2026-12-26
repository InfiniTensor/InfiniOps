#include <infini/ops/contracts/residual_rms_norm_backward.h>
#include <infini/ops/source_provider.h>

#include "../../../common/primary_handle.h"
#include "../../../stream_context.h"

#include <climits>

namespace infini::ops::metax::residual_backward {
using Bits = unsigned short;

struct Matrix {
  int rows, pitch;
  const Bits *dy, *x, *w;
  const float *r;
  const Bits *dsum;
  Bits *dx, *dskip, *dw;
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

// Same logical lanes as gpu::run_rows<512,10,true> for a full 4096 row.
// Keep the projection operands live and round before adding the skip gradient.
template<bool Offset, bool Add>
__global__ void residual_gradient(Matrix a) {
  const int row = blockIdx.x;
  const int base = row * 4096;
  const float r = a.r[row];
  float u[8], p[8], dot = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int col = threadIdx.x + i * 512;
    const float dy = widen(a.dy[base + col]);
    const float w = widen(a.w[col]);
    u[i] = widen(a.x[row * a.pitch + col]) * r;
    p[i] = Offset ? dy * (1.f + w) : widen(narrow(dy * w));
    dot += u[i] * p[i];
  }
  const float mean = row_sum<512>(dot) / 4096.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int index = base + threadIdx.x + i * 512;
    Bits value = narrow(r * (p[i] - mean * u[i]));
    if constexpr (Add) value = narrow(widen(value) + widen(a.dsum[index]));
    a.dx[index] = value;
    a.dskip[index] = value;
  }
}

// Preserve the eight strided accumulators and the 4/2/1 merge. Only the
// first 64 lanes need to read back the tile, with one block barrier.
template<bool Offset>
__global__ void weight_gradient(Matrix a) {
  const int t = threadIdx.x;
  const int col = blockIdx.x * 64 + t % 64;
  float total = 0.f;
#pragma unroll 16
  for (int row = t / 64; row < a.rows; row += 8) {
    const float u = widen(a.x[row * a.pitch + col]) * a.r[row];
    total += widen(a.dy[row * 4096 + col]) * (Offset ? u : widen(narrow(u)));
  }
  __shared__ float tile[512];
  tile[t] = total;
  __syncthreads();
  if (t < 64) {
    const float s0 = tile[t] + tile[t + 256];
    const float s1 = tile[t + 64] + tile[t + 320];
    const float s2 = tile[t + 128] + tile[t + 384];
    const float s3 = tile[t + 192] + tile[t + 448];
    a.dw[col] = narrow((s0 + s2) + (s1 + s3));
  }
}

inline void check_launch() {
  const auto error = mcGetLastError();
  if (error != mcSuccess) throw std::runtime_error(mcGetErrorString(error));
}

struct Rows final : sdk::Implementation<contracts::ResidualRmsNormBackward> {
  const ContextIdentity owner = current_context();

  Rows() {
    if (!owner.context) throw std::invalid_argument("MetaX residual RMSNorm backward needs an active context");
  }

  Support binding_support(const Context &) const override {
    if (!(current_context() == owner))
      return Support::No("MetaX residual RMSNorm backward requires its preparing context");
    return Support::Yes();
  }

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    const auto rows = a.sum.size(0), width = a.sum.size(1);
    const auto pitch = a.sum.stride(0);
    if (!owns_stream(ctx) || !rows || rows > 1024 || width != 4096 ||
        a.sum.stride(1) != 1 || pitch <= 0 || std::size_t(pitch) < width ||
        std::size_t(pitch) > INT_MAX / rows || !a.dy.IsContiguous() ||
        !a.w.IsContiguous() || !a.r.IsContiguous() || !a.dx.IsContiguous() ||
        !a.dskip.IsContiguous() || (a.dsum && !a.dsum->IsContiguous()) ||
        (a.dw && !a.dw->IsContiguous()))
      return Support::No("MetaX residual RMSNorm backward requires bounded rows, dense gradients and an explicit stream");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    const auto read = [](const Tensor &t) { return static_cast<const Bits *>(t.data()); };
    const auto write = [&](const Tensor &t) { return const_cast<Bits *>(read(t)); };
    const Matrix a{int(args.sum.size(0)), int(args.sum.stride(0)),
                   read(args.dy), read(args.sum), read(args.w),
                   static_cast<const float *>(args.r.data()), args.dsum ? read(*args.dsum) : nullptr,
                   write(args.dx), write(args.dskip),
                   args.dw ? write(*args.dw) : nullptr};
    const auto s = static_cast<mcStream_t>(ctx.stream);
    if (attrs.mode) launch<true>(a, s);
    else launch<false>(a, s);
  }

  template<bool Offset>
  static void launch(const Matrix &a, mcStream_t s) {
    check_launch();
    if (a.dsum) residual_gradient<Offset, true><<<a.rows, 512, 0, s>>>(a);
    else residual_gradient<Offset, false><<<a.rows, 512, 0, s>>>(a);
    check_launch();
    if (!a.dw) return;
    weight_gradient<Offset><<<64, 512, 0, s>>>(a);
    check_launch();
  }
};
} // namespace infini::ops::metax::residual_backward

using infini::ops::metax::residual_backward::Rows;
INFINIOPS_IMPLEMENTATION(VARIANT, Rows)
