#include <mcr/mc_runtime.h>
#include <cstdint>
#include "../../../stream_context.h"
#include "../../../common/primary_handle.h"
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/gemm.h"

#include "rank_eight.h"

namespace {
// Long rank-eight dot products would otherwise put all rows in at most
// four blocks. Give each row a block and hide memory latency by unrolling
// consecutive K values. Preserve the generic FP32 accumulation order.
template<bool Column, bool Packed = false>
__global__ void long_project(const BFloat *a, const BFloat *b, BFloat *y, float alpha) {
  constexpr int width = 17408;
  const int col = threadIdx.x;
  const int row = blockIdx.x;
  float sum = 0;
  if constexpr (Packed) {
#pragma unroll 8
    for (int k = 0; k < width; k += 8) {
      const auto x = load_pack<8, true>(a + row * width + k);
      const auto w = load_pack<8, true>(b + col * width + k);
#pragma unroll
      for (int i = 0; i < 8; ++i)
        sum += float(x.value[i]) * float(w.value[i]);
    }
  } else {
#pragma unroll 64
    for (int k = 0; k < width; ++k) {
      const float x = float(a[row * width + k]);
      const float w = float(b[Column ? col * width + k : k * 8 + col]);
      sum += x * w;
    }
  }
  y[row * 8 + col] = BFloat(alpha * sum);
}

// Eight rows share a block. Each thread still owns one output and
// consumes every group from left to right, with no partial reductions.
// For row-major B the eight neighboring threads read adjacent columns.
template<bool Column>
__global__ void ordered_project(const BFloat *a, const BFloat *b, BFloat *y,
                                int rows, int width, float alpha) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = index / 8, col = index % 8;
  if (row >= rows) return;
  float sum = 0;
#pragma unroll 16
  for (int k = 0; k < width; k += 8) {
    const auto x = load_pack<8, true>(a + row * width + k);
    Pack<8> w;
    if constexpr (Column) w = load_pack<8, true>(b + col * width + k);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      sum += float(x.value[i]) * float(Column ? w.value[i] : b[(k + i) * 8 + col]);
  }
  y[index] = BFloat(alpha * sum);
}

template<bool Packed>
__global__ void expand(const BFloat *a, const BFloat *b, BFloat *y,
                       int width, int tokens, float alpha) {
  const int col = blockIdx.x * 256 + threadIdx.x;
  const auto w = load_pack<8, Packed>(b + col * 8);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = blockIdx.y * 4 + i;
    if (row < tokens) {
      const auto x = load_pack<8, Packed>(a + row * 8);
      float sum = 0;
#pragma unroll
      for (int k = 0; k < 8; ++k)
        sum += float(x.value[k]) * float(w.value[k]);
      y[row * width + col] = BFloat(alpha * sum);
    }
  }
}

struct StridedGemm final : sdk::Implementation<contracts::Gemm>, RankEight {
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
    return Native::supports(ctx, args, attrs);
  }

  StridedGemm(const Context &, const Args &args, const Attrs &attrs) : RankEight(args, attrs) {
    if (!owner.context)
      throw std::invalid_argument("MetaX strided GEMM requires an active context");
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    check_launch();
    if (path != Path::Expand && path != Path::Project)
      return Native{}.execute(ctx, args, attrs);
    const auto *a = static_cast<const BFloat *>(args.a.data());
    const auto *b = static_cast<const BFloat *>(args.b.data());
    auto *y = static_cast<BFloat *>(const_cast<void *>(args.y.data()));
    const auto stream = static_cast<Stream>(ctx.stream);
    const float alpha = attrs.alpha.value_or(1.f);
    const auto addresses = reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b);
    if (path == Path::Project && k != 17408) {
      // Plans can rebind to offset views. Keep the original generic path
      // when a packet load would require stronger alignment.
      if (addresses % alignof(Pack<8>) != 0)
        return Native{}.execute(ctx, args, attrs);
      const int blocks = (m + 7) / 8;
      if (column)
        ordered_project<true><<<blocks, 64, 0, stream>>>(a, b, y, m, k, alpha);
      else
        ordered_project<false><<<blocks, 64, 0, stream>>>(a, b, y, m, k, alpha);
    } else if (path == Path::Project) {
      if (column && addresses % alignof(Pack<8>) == 0)
        long_project<true, true><<<m, 8, 0, stream>>>(a, b, y, alpha);
      else if (column) long_project<true><<<m, 8, 0, stream>>>(a, b, y, alpha);
      else long_project<false><<<m, 8, 0, stream>>>(a, b, y, alpha);
    } else {
      const dim3 grid(n / 256, (m + 3) / 4);
      if (addresses % alignof(Pack<8>) == 0)
        expand<true><<<grid, 256, 0, stream>>>(a, b, y, n, m, alpha);
      else
        expand<false><<<grid, 256, 0, stream>>>(a, b, y, n, m, alpha);
    }
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, StridedGemm)
