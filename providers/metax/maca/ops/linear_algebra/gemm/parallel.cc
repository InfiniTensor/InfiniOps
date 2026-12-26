#include <mcr/mc_runtime.h>
#include <cstdint>
#include "../../../stream_context.h"
#include "../../../common/primary_handle.h"
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/gemm.h"

#include "rank_eight.h"

namespace {
// Explicit selection only. Parallel FP32 sums can differ from increasing K
// for finite inputs with cancellation, even with the overflow retry below.
// A parallel partial sum can overflow before opposite signs cancel. Only
// exceptional outputs need the original increasing-K accumulation order.
__device__ BFloat finish(float sum, float alpha, const BFloat *a, int da,
                         const BFloat *b, int db, int k) {
  const BFloat result(alpha * sum);
  if (isfinite(float(result))) return result;
  float ordered = 0;
#pragma unroll 1
  for (int i = 0; i < k; ++i)
    ordered += float(a[i * da]) * float(b[i * db]);
  return BFloat(alpha * ordered);
}

// The logical layout fixes the reduction tree. Rebinding may change how a
// thread loads its group, never which products it accumulates or their order.
template<int Width, bool Column, bool Packed>
__global__ void project(const BFloat *a, const BFloat *b, BFloat *y, float alpha) {
  const int t = threadIdx.x;
  const int row = blockIdx.x;
  float sum[8] = {};
  if constexpr (Column) {
#pragma unroll 2
    for (int k = t * 4; k < Width; k += 4 * 128) {
      const auto x = load_pack<4, Packed>(a + row * Width + k);
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const auto w = load_pack<4, Packed>(b + c * Width + k);
#pragma unroll
        for (int i = 0; i < 4; ++i)
          sum[c] += float(x.value[i]) * float(w.value[i]);
      }
    }
  } else {
#pragma unroll 4
    for (int k = t; k < Width; k += 128) {
      const float x = float(a[row * Width + k]);
      const auto w = load_pack<8, Packed>(b + k * 8);
#pragma unroll
      for (int c = 0; c < 8; ++c)
        sum[c] += x * float(w.value[c]);
    }
  }
  __shared__ float partial[8][4];
#pragma unroll
  for (int c = 0; c < 8; ++c) {
#pragma unroll
    for (int step = 1; step < 32; step <<= 1)
      sum[c] += __shfl_xor_sync(~0ULL, sum[c], step, 32);
    if (t % 32 == 0) partial[c][t / 32] = sum[c];
  }
  __syncthreads();
  if (t < 8) {
    float v = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) v += partial[t][i];
    y[row * 8 + t] = finish(v, alpha, a + row * Width, 1,
                            b + (Column ? t * Width : t), Column ? 1 : 8, Width);
  }
}

// A is a transpose view of [tokens, width]. A block covers 16 hidden
// channels. Each of the 16 groups reduces a disjoint subset of tokens.
template<bool Packed>
__global__ void weight_gradient(const BFloat *a, const BFloat *b, BFloat *y,
                                int width, int tokens, float alpha) {
  const int t = threadIdx.x;
  const int row = blockIdx.x * 16 + t % 16;
  float sum[8] = {};
#pragma unroll 4
  for (int k = t / 16; k < tokens; k += 16) {
    const float x = float(a[k * width + row]);
    const auto w = load_pack<8, Packed>(b + k * 8);
#pragma unroll
    for (int c = 0; c < 8; ++c)
      sum[c] += x * float(w.value[c]);
  }
  __shared__ float partial[8][16][16];
#pragma unroll
  for (int c = 0; c < 8; ++c)
    partial[c][t / 16][t % 16] = sum[c];
  __syncthreads();
  if (t < 128) {
    const int c = t / 16;
    float v = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) v += partial[c][i][t % 16];
    y[row * 8 + c] = finish(v, alpha, a + row, width, b + c, 8, tokens);
  }
}

struct ParallelGemm final : sdk::Implementation<contracts::Gemm>, RankEight {
  using Args = contracts::Gemm::Args;
  using Attrs = contracts::Gemm::Attrs;

  const metax::ContextIdentity owner = metax::current_context();

  Support binding_support(const Context &) const override {
    if (!(metax::current_context() == owner))
      return Support::No("MetaX strided GEMM requires its preparing context");
    return Support::Yes();
  }

  static Support supports(const Context &ctx, const Args &args, const Attrs &attrs) {
    if (ctx.stream && !metax::owns_stream(ctx))
      return Support::No("MetaX strided GEMM requires a stream in the active context");
    auto support = Native::supports(ctx, args, attrs);
    if (!support) return support;
    const RankEight layout(args, attrs);
    if (layout.path == Path::Gradient || (layout.path == Path::Project && layout.k != 17408))
      return Support::Yes();
    return Support::No("parallel GEMM requires compact BF16 rank-eight projection or weight gradient");
  }

  ParallelGemm(const Context &, const Args &args, const Attrs &attrs) : RankEight(args, attrs) {
    if (!owner.context)
      throw std::invalid_argument("MetaX strided GEMM requires an active context");
  }

  template<int Width>
  void launch_project(Stream stream, const BFloat *a, const BFloat *b, BFloat *y,
                      float alpha) const {
    // Rebound addresses may have different alignment from the initial views.
    const auto addr_a = reinterpret_cast<std::uintptr_t>(a);
    const auto addr_b = reinterpret_cast<std::uintptr_t>(b);
    if (column) {
      if ((addr_a | addr_b) % alignof(Pack<4>) == 0)
        project<Width, true, true><<<m, 128, 0, stream>>>(a, b, y, alpha);
      else
        project<Width, true, false><<<m, 128, 0, stream>>>(a, b, y, alpha);
    } else if (addr_b % alignof(Pack<8>) == 0) {
      project<Width, false, true><<<m, 128, 0, stream>>>(a, b, y, alpha);
    } else {
      project<Width, false, false><<<m, 128, 0, stream>>>(a, b, y, alpha);
    }
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    check_launch();
    const auto *a = static_cast<const BFloat *>(args.a.data());
    const auto *b = static_cast<const BFloat *>(args.b.data());
    auto *y = static_cast<BFloat *>(const_cast<void *>(args.y.data()));
    const auto stream = static_cast<Stream>(ctx.stream);
    const float alpha = attrs.alpha.value_or(1.f);
    if (path == Path::Project) {
      if (k == 5120) {
        launch_project<5120>(stream, a, b, y, alpha);
      } else {
        launch_project<2560>(stream, a, b, y, alpha);
      }
    } else {
      if (reinterpret_cast<std::uintptr_t>(b) % alignof(Pack<8>) == 0)
        weight_gradient<true><<<m / 16, 256, 0, stream>>>(a, b, y, m, k, alpha);
      else
        weight_gradient<false><<<m / 16, 256, 0, stream>>>(a, b, y, m, k, alpha);
    }
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(VARIANT, ParallelGemm)
