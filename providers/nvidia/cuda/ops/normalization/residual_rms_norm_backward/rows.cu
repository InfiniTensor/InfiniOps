#include <infini/ops/contracts/residual_rms_norm_backward.h>
#include "../residual_rms_norm/rows.cuh"

namespace infini::ops::nvidia::residual {
struct Gradients {
  const Bits *dy, *dsum, *sum, *w;
  const float *stats;
  Bits *dx, *dskip, *dw;
  int rows, columns;
};

template<int Threads, int Items, bool Offset>
__global__ void project(Gradients a) {
  const int width = Items == 8 ? 4096 : a.columns;
  const int base = blockIdx.x * width;
  const float r = a.stats[blockIdx.x];
  float u[Items], p[Items], dot = 0.f;
  Bits skip[Items];
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int c = threadIdx.x + i * Threads;
    if (c >= width) continue;
    if (a.dsum) skip[i] = a.dsum[base + c];
    const float dy = widen(a.dy[base + c]), w = widen(a.w[c]);
    u[i] = widen(a.sum[base + c]) * r;
    p[i] = Offset ? dy * (1.f + w) : widen(narrow(dy * w));
    dot += p[i] * u[i];
  }
  const float mean = block_sum<Threads>(dot) / width;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int c = threadIdx.x + i * Threads;
    if (c >= width) continue;
    // The two BF16 conversions must not be folded into a single rounding.
    Bits dx = narrow(r * (p[i] - u[i] * mean));
    if (a.dsum) dx = narrow(widen(dx) + widen(skip[i]));
    a.dx[base + c] = dx;
    a.dskip[base + c] = dx;
  }
}

// One block owns each column tile. Reread the two BF16 operands in place of
// materializing FP32 products. The eight chains merge in fixed 4/2/1 order.
template<int Columns, bool Offset>
__global__ void weight_gradient(Gradients a) {
  const int t = threadIdx.x;
  const int c = blockIdx.x * Columns + t % Columns;
  float total = 0.f;
  if (c < a.columns) {
#pragma unroll 16
    for (int row = t / Columns; row < a.rows; row += 8) {
      const int k = row * a.columns + c;
      const float u = widen(a.sum[k]) * a.stats[row];
      total += widen(a.dy[k]) * (Offset ? u : widen(narrow(u)));
    }
  }
  __shared__ float tile[8 * Columns];
  tile[t] = total;
  __syncthreads();
  if (t < Columns && c < a.columns) {
    const float a0 = tile[t] + tile[t + 4 * Columns];
    const float a1 = tile[t + Columns] + tile[t + 5 * Columns];
    const float a2 = tile[t + 2 * Columns] + tile[t + 6 * Columns];
    const float a3 = tile[t + 3 * Columns] + tile[t + 7 * Columns];
    a.dw[c] = narrow((a0 + a2) + (a1 + a3));
  }
}

struct Backward final : Rows<contracts::ResidualRmsNormBackward> {
  template<bool Offset>
  static void launch(cudaStream_t stream, Gradients a) {
    dispatch(a.columns, [&](auto threads, auto items) {
      project<threads.value, items.value, Offset><<<a.rows, threads.value, 0, stream>>>(a);
    });
    PlanMetadata::check_launch();
    if (a.dw) {
      // Wider tiles amortize the eight strided accumulators on wide rows.
      // Retain more independent blocks for small channel counts.
      if (a.columns >= 4096)
        weight_gradient<64, Offset><<<(a.columns + 63) / 64, 512, 0, stream>>>(a);
      else
        weight_gradient<32, Offset><<<(a.columns + 31) / 32, 256, 0, stream>>>(a);
      PlanMetadata::check_launch();
    }
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const Gradients g{read(a.dy), a.dsum ? read(*a.dsum) : nullptr, read(a.sum), read(a.w),
                      static_cast<const float *>(a.r.data()), write(a.dx), write(a.dskip),
                      a.dw ? write(*a.dw) : nullptr, int(a.sum.size(0)), int(a.sum.size(1))};
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    PlanMetadata::check_launch();
    if (v.mode) launch<true>(stream, g);
    else launch<false>(stream, g);
  }
};
} // namespace infini::ops::nvidia::residual

using infini::ops::nvidia::residual::Backward;
INFINIOPS_IMPLEMENTATION(VARIANT, Backward)
