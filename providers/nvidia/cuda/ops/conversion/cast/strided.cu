#include <cuda_runtime.h>
#include "../../../../../common/gpu/cast.h"

namespace {
// Each CTA stays inside a contiguous row. Row strides are in elements.
__global__ void cast_rows(const BFloat *src, float *dst, Size width,
                          Size in_pitch, Size out_pitch) {
  const Size row = blockIdx.y;
  for (Size i = Size(blockIdx.x) * blockDim.x + threadIdx.x; i < width;
       i += Size(gridDim.x) * blockDim.x)
    dst[row * out_pitch + i] = float(src[row * in_pitch + i]);
}

struct RowCast final : FloatingKernel<contracts::Cast> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return Native::supports(ctx, a, v);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto &x = a.input;
    const auto &y = a.out;
    if (x.dtype() == DataType::kBFloat16 && y.dtype() == DataType::kFloat32 &&
        x.ndim() == 2 && y.ndim() == 2 && x.shape() == y.shape() &&
        x.size(0) > 0 && x.size(0) <= 65535 &&
        x.size(1) >= 1024 && x.stride(1) == 1 && y.stride(1) == 1 &&
        x.stride(0) >= 0 && y.stride(0) >= 0 &&
        Size(x.stride(0)) >= x.size(1) && Size(y.stride(0)) >= y.size(1)) {
      const dim3 grid(blocks(x.size(1)), unsigned(x.size(0)));
      cast_rows<<<grid, 256, 0, static_cast<Stream>(ctx.stream)>>>(
          static_cast<const BFloat *>(x.data()), static_cast<float *>(const_cast<void *>(y.data())),
          x.size(1), Size(x.stride(0)), Size(y.stride(0)));
      check_launch();
      return;
    }
    Native{}.execute(ctx, a, v);
  }
};
} // namespace
INFINIOPS_IMPLEMENTATION(DOMAIN, RowCast)
