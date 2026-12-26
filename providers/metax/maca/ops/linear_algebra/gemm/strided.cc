#include <mcr/mc_runtime.h>
#include <cstdint>
#include "../../../stream_context.h"
#include "../../../common/primary_handle.h"
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/gemm.h"

namespace {
template<int Count> struct alignas(2 * Count) Pack {
  BFloat value[Count];
};

template<int Count, bool Packed>
__device__ Pack<Count> load_pack(const BFloat *p) {
  Pack<Count> result;
  if constexpr (Packed) {
    __builtin_memcpy(&result, __builtin_assume_aligned(p, alignof(Pack<Count>)), sizeof(result));
  } else {
#pragma unroll
    for (int i = 0; i < Count; ++i) result.value[i] = p[i];
  }
  return result;
}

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

struct StridedGemm final : sdk::Implementation<contracts::Gemm> {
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

  // Native::supports limits the output count to floor(2^24 / K).
  // Specialize only row-major A and compact B with a dense destination.
  int rows = 0;
  bool column = false;

  StridedGemm(const Context &, const Args &args, const Attrs &attrs) {
    if (!owner.context)
      throw std::invalid_argument("MetaX strided GEMM requires an active context");
    for (const Tensor *t : {&args.a, &args.b, &args.y})
      if (t->ndim() != 2 || t->dtype() != DataType::kBFloat16) return;
    const int ta = attrs.trans_a.value_or(0), tb = attrs.trans_b.value_or(0);
    if (!args.y.IsContiguous() || args.y.size(1) != 8 ||
        args.a.size(1 - ta) != 17408 || args.a.stride(ta) != 17408 ||
        args.a.stride(1 - ta) != 1)
      return;
    column = args.b.stride(tb) == 1 && args.b.stride(1 - tb) == 17408;
    if (column || (args.b.stride(tb) == 8 && args.b.stride(1 - tb) == 1))
      rows = static_cast<int>(args.y.size(0));
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    check_launch();
    if (!rows) return Native{}.execute(ctx, args, attrs);
    const auto *a = static_cast<const BFloat *>(args.a.data());
    const auto *b = static_cast<const BFloat *>(args.b.data());
    auto *y = static_cast<BFloat *>(const_cast<void *>(args.y.data()));
    const auto stream = static_cast<Stream>(ctx.stream);
    const float alpha = attrs.alpha.value_or(1.f);
    const auto addresses = reinterpret_cast<std::uintptr_t>(a) | reinterpret_cast<std::uintptr_t>(b);
    if (column && addresses % alignof(Pack<8>) == 0)
      long_project<true, true><<<rows, 8, 0, stream>>>(a, b, y, alpha);
    else if (column) long_project<true><<<rows, 8, 0, stream>>>(a, b, y, alpha);
    else long_project<false><<<rows, 8, 0, stream>>>(a, b, y, alpha);
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, StridedGemm)
