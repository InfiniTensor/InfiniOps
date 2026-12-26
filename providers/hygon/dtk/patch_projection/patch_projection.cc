#include <infini/ops/contracts/patch_projection.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>

// Use the native stream ownership query without mixing HIP and DTK headers.
extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Contract = contracts::PatchProjection;
using B = __nv_bfloat16;
constexpr auto device = Device::Type::kHygon;
constexpr int side = 896, channels = 1152, tile = 64, threads = 256;

// Every row and channel pitch is even. Recheck the base addresses on
// every submission so a rebound view may start one BF16 into storage.
template <bool paired>
__device__ void read_pair(B (&dst)[2], const B *src) {
  if constexpr (paired)
    __builtin_memcpy(dst, __builtin_assume_aligned(src, 4), sizeof(dst));
  else {
    dst[0] = src[0];
    dst[1] = src[1];
  }
}

// Each block covers a full image strip of 64 patches and 64 filters.
template <bool paired>
__global__ void project(const B *x, const B *w, const B *bias, B *y) {
  // Alternating buffers allow the next row to overwrite the previous
  // buffer after a single block barrier per row.
  __shared__ float pixels[2][14][tile], filters[2][14][tile];
  constexpr int rows = threads / 16;
  const int lane = threadIdx.x, c = lane % 16, p = lane / 16;
  const int first = blockIdx.y * tile;
  float acc[tile / rows][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float b = bias ? __bfloat162float(bias[first + c + 16 * j]) : 0.f;
#pragma unroll
    for (int i = 0; i < tile / rows; ++i)
      acc[i][j] = b;
  }
  // Each kernel row has seven pairs per patch. Consecutive lanes
  // fetch a contiguous image row and short runs within each filter.
  constexpr int pairs = tile * 7, loads = (pairs + threads - 1) / threads;
  B next_x[loads][2], next_w[loads][2];
  auto fetch = [&](int r) {
    const int line = (r / 14 * side + blockIdx.x * 14 + r % 14) * side;
#pragma unroll
    for (int n = 0; n < loads; ++n) {
      const int k = lane + n * threads;
      if (k < pairs) {
        read_pair<paired>(next_x[n], x + line + k * 2);
        read_pair<paired>(next_w[n], w + (first + k / 7) * 588 + r * 14 + k % 7 * 2);
      }
    }
  };
  fetch(0);
  for (int r = 0; r < 42; ++r) {
    const int s = r % 2;
#pragma unroll
    for (int n = 0; n < loads; ++n) {
      const int k = lane + n * threads;
      if (k < pairs) {
        const int item = k / 7, col = k % 7 * 2;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          pixels[s][col + t][item] = __bfloat162float(next_x[n][t]);
          filters[s][col + t][item] = __bfloat162float(next_w[n][t]);
        }
      }
    }
    // Overlap the following row's global loads with the current FMAs.
    if (r < 41) fetch(r + 1);
    __syncthreads();
    // Keep the convolution's input-channel, row, column FMA order.
#pragma unroll
    for (int k = 0; k < 14; ++k)
#pragma unroll
      for (int i = 0; i < tile / rows; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[i][j] = fmaf(pixels[s][k][p + rows * i], filters[s][k][c + 16 * j], acc[i][j]);
  }
#pragma unroll
  for (int i = 0; i < tile / rows; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      y[(blockIdx.x * tile + p + rows * i) * channels + first + c + 16 * j] =
          __float2bfloat16(acc[i][j]);
}

struct Plan final : sdk::Implementation<Contract> {
  static Support accepts(const Context &ctx, const Args &a, const Attrs &) {
    if (ctx.device.type() != device || a.x.ndim() != 4 || a.x.size(0) != 1 ||
        a.x.size(1) != 3 || a.x.size(2) != side || a.x.size(3) != side ||
        a.w.size(0) != channels || a.w.size(2) != 14 || a.w.size(3) != 14 ||
        !a.x.IsContiguous() || !a.w.IsContiguous() || !a.y.IsContiguous() ||
        (a.bias && !a.bias->IsContiguous()))
      return Support::No("expected compact BF16 RGB 896x896 with 1152 filters of size 14x14");
    int current = -1, owner = -1;
    cudaDeviceProp props{};
    if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index() ||
        (ctx.stream && (hipStreamGetDevice(ctx.stream, &owner) || owner != current)) ||
        cudaGetDeviceProperties(&props, current) != cudaSuccess ||
        props.maxThreadsPerBlock < threads || props.sharedMemPerBlock < 4 * 14 * tile * sizeof(float) ||
        props.maxGridSize[0] < tile || props.maxGridSize[1] < channels / tile)
      return Support::No("patch projection requires its owning DTK device and stream");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto x = static_cast<const B *>(a.x.data());
    const auto w = static_cast<const B *>(a.w.data());
    const auto bias = a.bias ? static_cast<const B *>(a.bias->data()) : nullptr;
    auto y = static_cast<B *>(const_cast<void *>(a.y.data()));
    const dim3 grid(tile, channels / tile);
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) % 4 == 0)
      project<true><<<grid, threads, 0, stream>>>(x, w, bias, y);
    else
      project<false><<<grid, threads, 0, stream>>>(x, w, bias, y);
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};

struct hygon_dtk_patch_projection {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_patch_projection::publish(sdk::Registry &registry) {
    registry.add_variant<Contract>({
        "hygon.dtk.patch_projection.rgb896", Contract::hash, Plan::accepts,
        [](const Context &, const Contract::Args &, const Contract::Attrs &) {
          return std::make_unique<Plan>();
        }, device});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_patch_projection)
