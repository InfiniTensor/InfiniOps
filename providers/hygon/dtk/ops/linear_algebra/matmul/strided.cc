#include <cuda_runtime.h>
#include "../../../../../common/gpu/matmul.h"

namespace {
// Both panels are addressed as [free axis, reduction axis]. Right-align
// the batch strides once, leaving absent and broadcast axes at zero.
struct Panel {
  const BFloat *data;
  Size outer, inner, batch[3]{};

  Panel(const Tensor &t, bool right)
      : data(static_cast<const BFloat *>(t.data())),
        outer(t.stride(right ? -1 : -2)), inner(t.stride(right ? -2 : -1)) {
    for (Size i = 0; i + 2 < t.ndim(); ++i)
      if (t.size(i) > 1) batch[5 - t.ndim() + i] = t.stride(i);
  }

  __device__ void select(unsigned index, unsigned groups, unsigned heads) {
    data += (index / heads / groups) * batch[0] +
            (index / heads % groups) * batch[1] + (index % heads) * batch[2];
  }

  // Coalesce along the unit stride for either orientation. The shared
  // layout is the same for QK^T, dS K and dS^T Q.
  __device__ void load(float tile[16][65], int base, int width, int start, int k) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int lane = threadIdx.x + 256 * i;
      const int x = inner == 1 ? lane / 16 : lane % 64;
      const int t = inner == 1 ? lane % 16 : lane / 64;
      tile[t][x] = base + x < width && start + t < k
                       ? float(data[(base + x) * outer + (start + t) * inner])
                       : 0.f;
    }
  }
};

__global__ void tiled_matmul(Panel a, Panel b, BFloat *out, int m, int n, int k,
                             unsigned groups, unsigned heads) {
  __shared__ float left[16][65], right[16][65];
  const int row = blockIdx.y * 64, col = blockIdx.x * 64;
  const int y = threadIdx.x / 16, x = threadIdx.x % 16;
  a.select(blockIdx.z, groups, heads);
  b.select(blockIdx.z, groups, heads);
  out += Size(blockIdx.z) * m * n;

  // Keep each dot product in K order and round only at the final store.
  float sum[4][4]{};
  for (int start = 0; start < k; start += 16) {
    a.load(left, row, m, start, k);
    b.load(right, col, n, start, k);
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 16; ++t)
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
          sum[i][j] += left[t][y + i * 16] * right[t][x + j * 16];
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = row + y + i * 16;
    for (int j = 0; j < 4; ++j) {
      const int c = col + x + j * 16;
      if (r < m && c < n) out[r * n + c] = BFloat(sum[i][j]);
    }
  }
}

struct Matmul final : PrecisionKernel<contracts::Matmul> {
  static bool tiled(const Args &a) {
    if (a.input.dtype() != DataType::kBFloat16 || a.input.ndim() < 2 ||
        a.other.ndim() < 2 || a.out.ndim() > 5 || !a.out.IsContiguous())
      return false;
    for (const auto *t : {&a.input, &a.other})
      if (t->stride(-1) != 1 && t->stride(-2) != 1) return false;
    const Size m = a.out.size(-2), n = a.out.size(-1), k = a.input.size(-1);
    return m >= 16 && n >= 16 && k >= 16 && m <= 2048 && n <= 2048 &&
           k <= 2048 && a.out.numel() / m / n <= 64;
  }

  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    return tiled(a) ? domain(ctx, a) : Native::supports(ctx, a, v);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!tiled(a)) return Native{}.execute(ctx, a, v);
    const unsigned m = a.out.size(-2), n = a.out.size(-1);
    const unsigned heads = a.out.ndim() >= 3 ? a.out.size(-3) : 1;
    const unsigned groups = a.out.ndim() >= 4 ? a.out.size(-4) : 1;
    const dim3 grid((n + 63) / 64, (m + 63) / 64, a.out.numel() / m / n);
    tiled_matmul<<<grid, 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Panel(a.input, false), Panel(a.other, true),
        static_cast<BFloat *>(const_cast<void *>(a.out.data())), m, n,
        a.input.size(-1), groups, heads);
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Matmul)
