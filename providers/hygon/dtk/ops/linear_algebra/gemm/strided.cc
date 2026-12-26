#include <cuda_runtime.h>
#include "../../../../../common/gpu/gemm.h"

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
constexpr int width = 2560;
constexpr int rank = 8;

// One lane owns one whole dot product. Unrolling exposes independent loads
// without partitioning K or changing the FP32 dependency chain.
template <bool Transposed>
__global__ void project_2560(const BFloat *x, const BFloat *w, BFloat *y, int rows) {
  const int row = blockIdx.x * 8 + threadIdx.y;
  const int col = threadIdx.x;
  if (row >= rows) return;
  float sum = 0.f;
#pragma unroll 32
  for (int k = 0; k < width; ++k) {
    const int index = Transposed ? col * width + k : k * rank + col;
    // Match the generic DTK FMA even when rounding the product alone would overflow.
    sum = __builtin_fmaf(float(x[row * width + k]), float(w[index]), sum);
  }
  y[row * rank + col] = BFloat(sum);
}

enum class Layout { Other, Rows, Columns };

struct StridedGemm final : sdk::Implementation<contracts::Gemm> {
  static Layout projection(const Args &args, const Attrs &attrs) {
    const auto &a = args.a, &b = args.b, &y = args.y;
    if (!attrs.allow_reduced_precision_reduction || !attrs.allow_split_k ||
        attrs.trans_a.value_or(0) || attrs.alpha.value_or(1.f) != 1.f ||
        a.dtype() != DataType::kBFloat16 || b.dtype() != a.dtype() || y.dtype() != a.dtype() ||
        a.ndim() != 2 || b.ndim() != 2 || y.ndim() != 2 ||
        a.size(1) != width || y.size(1) != rank || y.size(0) < 256 || y.size(0) > 384 ||
        a.stride(1) != 1 || a.stride(0) != width || y.stride(1) != 1 || y.stride(0) != rank)
      return Layout::Other;
    const int k = attrs.trans_b.value_or(0);
    if (b.stride(k) == rank && b.stride(1 - k) == 1) return Layout::Rows;
    if (b.stride(k) == 1 && b.stride(1 - k) == width) return Layout::Columns;
    return Layout::Other;
  }

  static Support supports(const Context &ctx, const Args &args, const Attrs &attrs) {
    auto support = Native::supports(ctx, args, attrs);
    if (support && ctx.stream && projection(args, attrs) != Layout::Other) {
      int owner = -1;
      if (hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != ctx.device.index())
        return Support::No("Hygon projection requires a stream on the owning device");
    }
    return support;
  }

  void execute(const Context &ctx, const Args &args, const Attrs &attrs) override {
    const auto layout = projection(args, attrs);
    if (layout == Layout::Other)
      return Native{}.execute(ctx, args, attrs);
    auto x = static_cast<const BFloat *>(args.a.data());
    auto w = static_cast<const BFloat *>(args.b.data());
    auto y = static_cast<BFloat *>(const_cast<void *>(args.y.data()));
    const int rows = args.y.size(0);
    const auto stream = static_cast<Stream>(ctx.stream);
    const dim3 block(rank, 8);
    if (layout == Layout::Columns)
      project_2560<true><<<(rows + 7) / 8, block, 0, stream>>>(x, w, y, rows);
    else
      project_2560<false><<<(rows + 7) / 8, block, 0, stream>>>(x, w, y, rows);
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, StridedGemm)
