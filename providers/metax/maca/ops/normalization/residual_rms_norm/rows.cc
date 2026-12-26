#include <infini/ops/contracts/residual_rms_norm.h>
#include <infini/ops/source_provider.h>

#include "row_math.h"

namespace infini::ops::metax::residual {
struct Matrix {
  int rows, width;
  const Bits *x, *skip, *w;
  Bits *sum, *y;
  float *r;
  float eps;
};

// Width == 0 selects the masked short-row path. Match the logical lane
// order of the standalone RMS reduction, including its FP32 warp totals.
template<int Width, bool Offset>
__global__ void add_normalize(Matrix a) {
  constexpr int threads = Width ? 512 : 128;
  constexpr int items = Width ? Width / threads : 1;
  const int width = Width ? Width : a.width;
  const int base = blockIdx.x * width;
  float x[items], weight[items], square = 0.f;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = threadIdx.x + i * threads;
    if (!Width && col >= width) continue;
    const int index = base + col;
    weight[i] = widen(a.w[col]);
    // Both statistics and affine must consume the *stored* BF16 sum.
    const Bits value = narrow<0x7fff>(widen(a.x[index]) + widen(a.skip[index]));
    a.sum[index] = value;
    x[i] = widen(value);
    square += x[i] * x[i];
  }
  const float r = rsqrtf(row_sum<threads>(square) / width + a.eps);
  if (!threadIdx.x) a.r[blockIdx.x] = r;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = threadIdx.x + i * threads;
    if (!Width && col >= width) continue;
    const float u = x[i] * r;
    a.y[base + col] = narrow(Offset ? u * (1.f + weight[i]) : widen(narrow(u)) * weight[i]);
  }
}

// Pair adjacent columns without changing the FP32 summation tree. Each
// physical lane handles an even/odd pair of the 512 logical lanes.
template<int Width, bool Offset>
__global__ void paired_normalize(Matrix a) {
  constexpr int items = Width / 512;
  const int base = blockIdx.x * Width;
  float x[items][2], w[items][2], even = 0.f, odd = 0.f;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int col = 2 * threadIdx.x + i * 512;
    const int index = base + col;
    alignas(4) Bits input[2], skip[2], weight[2], sum[2];
    __builtin_memcpy(input, __builtin_assume_aligned(a.x + index, 4), 4);
    __builtin_memcpy(skip, __builtin_assume_aligned(a.skip + index, 4), 4);
    __builtin_memcpy(weight, __builtin_assume_aligned(a.w + col, 4), 4);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      sum[j] = narrow<0x7fff>(widen(input[j]) + widen(skip[j]));
      x[i][j] = widen(sum[j]);
      w[i][j] = widen(weight[j]);
    }
    __builtin_memcpy(__builtin_assume_aligned(a.sum + index, 4), sum, 4);
    even += x[i][0] * x[i][0];
    odd += x[i][1] * x[i][1];
  }
#pragma unroll
  for (int step = 8; step; step >>= 1) {
    even += __shfl_xor_sync(~0ULL, even, step, 32);
    odd += __shfl_xor_sync(~0ULL, odd, step, 32);
  }
  __shared__ float sums[16];
  if (!(threadIdx.x & 15)) sums[threadIdx.x >> 4] = even + odd;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) total += sums[j];
  const float r = rsqrtf(total / Width + a.eps);
  if (!threadIdx.x) a.r[blockIdx.x] = r;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int index = base + 2 * threadIdx.x + i * 512;
    alignas(4) Bits y[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float u = x[i][j] * r;
      y[j] = narrow(Offset ? u * (1.f + w[i][j]) : widen(narrow(u)) * w[i][j]);
    }
    __builtin_memcpy(__builtin_assume_aligned(a.y + index, 4), y, 4);
  }
}

struct Rows final : sdk::Implementation<contracts::ResidualRmsNorm> {
  const ContextIdentity owner = current_context();

  Rows() {
    if (!owner.context) throw std::invalid_argument("MetaX residual RMSNorm needs an active context");
  }

  Support binding_support(const Context &) const override {
    if (!(current_context() == owner))
      return Support::No("MetaX residual RMSNorm requires its preparing context");
    return Support::Yes();
  }

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!owns_stream(ctx) || !supported_shape(a.x.size(0), a.x.size(1)) ||
        !a.x.IsContiguous() || !a.skip.IsContiguous() || !a.w.IsContiguous() ||
        !a.sum.IsContiguous() || !a.y.IsContiguous() || !a.r.IsContiguous())
      return Support::No("MetaX residual RMSNorm requires bounded dense rows and an explicit stream");
    return Support::Yes();
  }

  template<bool Offset>
  static void launch(const Matrix &a, mcStream_t s) {
    const auto aligned = !((reinterpret_cast<std::uintptr_t>(a.x) |
                            reinterpret_cast<std::uintptr_t>(a.skip) |
                            reinterpret_cast<std::uintptr_t>(a.w) |
                            reinterpret_cast<std::uintptr_t>(a.sum) |
                            reinterpret_cast<std::uintptr_t>(a.y)) & 3u);
    if (aligned && a.width == 4096) paired_normalize<4096, Offset><<<a.rows, 256, 0, s>>>(a);
    else if (aligned && a.width == 2560) paired_normalize<2560, Offset><<<a.rows, 256, 0, s>>>(a);
    else if (a.width == 4096) add_normalize<4096, Offset><<<a.rows, 512, 0, s>>>(a);
    else if (a.width == 2560) add_normalize<2560, Offset><<<a.rows, 512, 0, s>>>(a);
    else add_normalize<0, Offset><<<a.rows, 128, 0, s>>>(a);
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    const auto read = [](const Tensor &t) { return static_cast<const Bits *>(t.data()); };
    const Matrix a{int(args.x.size(0)), int(args.x.size(1)), read(args.x), read(args.skip), read(args.w),
                   const_cast<Bits *>(read(args.sum)), const_cast<Bits *>(read(args.y)),
                   static_cast<float *>(const_cast<void *>(args.r.data())), attrs.eps};
    const auto s = static_cast<mcStream_t>(ctx.stream);
    check_launch();
    if (attrs.mode) launch<true>(a, s);
    else launch<false>(a, s);
    check_launch();
  }
};
} // namespace infini::ops::metax::residual

using infini::ops::metax::residual::Rows;
INFINIOPS_IMPLEMENTATION(VARIANT, Rows)
