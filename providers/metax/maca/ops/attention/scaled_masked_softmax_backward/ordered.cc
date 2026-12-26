#include "../scaled_masked_softmax/row.h"
#include <infini/ops/contracts/scaled_masked_softmax_backward.h>

namespace {
using namespace infini::ops;
using namespace metax::masked;

template<int Items, bool Tall = false>
__global__ void backward(const Bits *dprob, const float *p32, Bits *dscore,
                         int rows, int width, float scale) {
  const unsigned row = Tall ? blockIdx.y * gridDim.x + blockIdx.x : blockIdx.x;
  if constexpr (Tall) {
    if (row >= rows) return;
  }

  float dy[Items], p[Items], dot = 0.f;
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int j = threadIdx.x + i * threads;
    const int index = row * width + j;
    if (j < width) {
      dy[i] = widen(dprob[index]);
      p[i] = p32[index];
      dot += dy[i] * p[i];
    }
  }
  // The C500 gradient benefits from folding the two waves entirely
  // in shared memory while the upstream values stay in registers.
  __shared__ float partial[threads];
  const int lane = threadIdx.x;
  partial[lane] = dot;
  __syncthreads();
#pragma unroll
  for (int step = threads / 2; step; step /= 2) {
    if (lane < step) partial[lane] += partial[lane + step];
    __syncthreads();
  }
  dot = partial[0];
#pragma unroll
  for (int i = 0; i < Items; ++i) {
    const int j = threadIdx.x + i * threads;
    const int index = row * width + j;
    if (j < width) {
      const float vjp = (dy[i] - dot) * p[i];
      dscore[index] = narrow(widen(narrow(vjp)) * scale);
    }
  }
}

struct Backward final : Ordered<contracts::ScaledMaskedSoftmaxBackward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return dense(ctx, a);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const unsigned k = a.p32.size(3), rows = a.p32.numel() / k;
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    const auto *dy = static_cast<const Bits *>(a.dprob.data());
    const auto *p = static_cast<const float *>(a.p32.data());
    auto *dx = static_cast<Bits *>(const_cast<void *>(a.dscore.data()));
    check_launch();
    if (rows > 65535)
      backward<8, true><<<grid(rows), threads, 0, stream>>>(dy, p, dx, rows, k, v.scale);
    else if (k <= 512)
      backward<4><<<rows, threads, 0, stream>>>(dy, p, dx, rows, k, v.scale);
    else
      backward<8><<<rows, threads, 0, stream>>>(dy, p, dx, rows, k, v.scale);
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(VARIANT, Backward)
