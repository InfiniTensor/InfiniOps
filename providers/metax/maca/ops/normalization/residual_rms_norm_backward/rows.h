#pragma once
#include <infini/ops/contracts/residual_rms_norm_backward.h>
#include <infini/ops/source_provider.h>

#include "../residual_rms_norm/row_math.h"

#include <climits>

namespace infini::ops::metax::residual_backward {
using namespace residual;

struct Matrix {
  int rows, width, pitch;
  const Bits *dy, *x, *w;
  const float *r;
  const Bits *dsum;
  Bits *dx, *dskip, *dw;
};

// Same logical lanes as gpu::run_rows<512,10,true> for both text widths.
// Keep the projection operands live and round before adding the skip gradient.
template<int Width, bool Offset, bool Add, bool Paired>
__global__ void residual_gradient(Matrix a) {
  const int row = blockIdx.x;
  constexpr int Threads = Width ? 512 : 128;
  constexpr int items = Width ? Width / Threads : 1;
  const int width = Width ? Width : a.width;
  const int base = row * width;
  const float r = a.r[row];
  Bits residual[items];
  float u[items], p[items], dot = 0.f;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = threadIdx.x + i * Threads;
    if (Threads == 128 && col >= width) continue;
    if constexpr (Add) residual[i] = a.dsum[base + col];
    const float dy = widen(a.dy[base + col]);
    const float w = widen(a.w[col]);
    u[i] = widen(a.x[row * a.pitch + col]) * r;
    p[i] = Offset ? dy * (1.f + w) : widen(narrow(dy * w));
    dot += u[i] * p[i];
  }
  const float mean = row_sum<Threads>(dot) / width;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = threadIdx.x + i * Threads;
    if (Threads == 128 && col >= width) continue;
    const int index = base + col;
    Bits value = narrow(r * (p[i] - mean * u[i]));
    if constexpr (Add) value = narrow<Paired ? 0x7fff : 0x7fc0>(widen(value) + widen(residual[i]));
    a.dx[index] = value;
    a.dskip[index] = value;
  }
}

// Preserve the eight strided accumulators and the 4/2/1 merge. Only the
// first 64 lanes need to read back the tile, with one block barrier.
template<int Width, bool Offset>
__global__ void weight_gradient(Matrix a) {
  const int t = threadIdx.x;
  const int col = blockIdx.x * 64 + t % 64;
  float total = 0.f;
#pragma unroll 16
  for (int row = t / 64; row < a.rows; row += 8) {
    const float u = widen(a.x[row * a.pitch + col]) * a.r[row];
    total += widen(a.dy[row * Width + col]) * (Offset ? u : widen(narrow(u)));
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

// Short rows use the generic 32-chain reduction, including partial tiles.
template<bool Offset>
__global__ void short_weight_gradient(Matrix a) {
  const int t = threadIdx.x;
  const int col = blockIdx.x * 8 + t % 8;
  float total = 0.f;
  if (col < a.width) {
    for (int row = t / 8; row < a.rows; row += 32) {
      const float u = widen(a.x[row * a.pitch + col]) * a.r[row];
      total += widen(a.dy[row * a.width + col]) * (Offset ? u : widen(narrow(u)));
    }
  }
  __shared__ float tile[256];
  tile[t] = total;
  __syncthreads();
#pragma unroll
  for (int step = 128; step >= 8; step >>= 1) {
    if (t < step) tile[t] += tile[t + step];
    __syncthreads();
  }
  if (t < 8 && col < a.width) a.dw[col] = narrow(tile[t]);
}

// The original explicit rows provider follows the generic fused GPU
// canonical NaN. The paired provider reproduces a separate MACA Add.
template<bool Paired>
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
    if (!owns_stream(ctx) || !supported_shape(rows, width) || (!Paired && width == 2560) ||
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
    const Matrix a{int(args.sum.size(0)), int(args.sum.size(1)), int(args.sum.stride(0)),
                   read(args.dy), read(args.sum), read(args.w),
                   static_cast<const float *>(args.r.data()), args.dsum ? read(*args.dsum) : nullptr,
                   write(args.dx), write(args.dskip),
                   args.dw ? write(*args.dw) : nullptr};
    const auto s = static_cast<mcStream_t>(ctx.stream);
    if (attrs.mode) dispatch<true>(a, s);
    else dispatch<false>(a, s);
  }

  template<bool Offset>
  static void dispatch(const Matrix &a, mcStream_t s) {
    if (a.width == 4096) launch<4096, Offset>(a, s);
    else if (Paired && a.width == 2560) launch<2560, Offset>(a, s);
    else launch<0, Offset>(a, s);
  }

  template<int Width, bool Offset>
  static void launch(const Matrix &a, mcStream_t s) {
    constexpr int Threads = Width ? 512 : 128;
    check_launch();
    if (a.dsum) residual_gradient<Width, Offset, true, Paired><<<a.rows, Threads, 0, s>>>(a);
    else residual_gradient<Width, Offset, false, Paired><<<a.rows, Threads, 0, s>>>(a);
    check_launch();
    if (!a.dw) return;
    if constexpr (Threads == 128)
      short_weight_gradient<Offset><<<(a.width + 7) / 8, 256, 0, s>>>(a);
    else
      weight_gradient<Width, Offset><<<Width / 64, 512, 0, s>>>(a);
    check_launch();
  }
};
} // namespace infini::ops::metax::residual_backward
