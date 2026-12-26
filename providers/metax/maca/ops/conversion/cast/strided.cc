#include <mcr/mc_runtime.h>
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/cast.h"

namespace {
// Mixed-precision cat.out converts each contiguous shard directly into its
// columns of the reduction buffer. A block stays within one output row.
template<unsigned Width>
__global__ void cast_shard(const BFloat *input, float *output, unsigned cols, Size pitch) {
  const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * Width;
  if (i >= cols) return;
  input += Size(blockIdx.y) * cols + i;
  output += Size(blockIdx.y) * pitch + i;
  if constexpr (Width == 1) {
    *output = float(*input);
  } else {
    BFloat x[Width];
    float y[Width];
    __builtin_memcpy(x, __builtin_assume_aligned(input, sizeof(x)), sizeof(x));
#pragma unroll
    for (unsigned j = 0; j < Width; ++j) y[j] = float(x[j]);
    __builtin_memcpy(__builtin_assume_aligned(output, sizeof(y)), y, sizeof(y));
  }
}

struct StridedCast final : sdk::Implementation<contracts::Cast> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return Native::supports(ctx, a, v);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto &x = a.input;
    const auto &y = a.out;
    // Short bias and normalization shards do not amortize the row grid.
    constexpr Size min_columns = 32 * 1024;
    if (x.dtype() != DataType::kBFloat16 || y.dtype() != DataType::kFloat32 ||
        y.ndim() != 2 || y.size(0) != 8 || y.size(1) < min_columns || y.stride(1) != 1 ||
        y.IsContiguous() || !x.IsContiguous() || x.shape() != y.shape() ||
        y.numel() > UINT32_MAX)
      return Native{}.execute(ctx, a, v);

    const unsigned cols = y.size(1);
    const Size pitch = y.stride(0);
    const auto *src = static_cast<const BFloat *>(x.data());
    auto *dst = static_cast<float *>(const_cast<void *>(y.data()));
    const auto stream = static_cast<Stream>(ctx.stream);
    constexpr unsigned threads = 256;
    // Check the actual binding and both row strides, including the last row.
    if (cols % 4 == 0 && pitch % 4 == 0 &&
        reinterpret_cast<std::uintptr_t>(src) % 8 == 0 &&
        reinterpret_cast<std::uintptr_t>(dst) % 16 == 0)
      cast_shard<4><<<dim3((cols - 1) / (4 * threads) + 1, 8), threads, 0, stream>>>(
          src, dst, cols, pitch);
    else
      cast_shard<1><<<dim3((cols - 1) / threads + 1, 8), threads, 0, stream>>>(
          src, dst, cols, pitch);
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, StridedCast)
