#include <musa_runtime.h>
#include <sqmma.h>

#include <type_traits>

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/ops/grouped_int8_scaled_mm/kernel.h"

namespace infini::ops {
namespace {
using BF = __mt_bfloat16;
// Process a compact expert interval in 16-row tiles. The final K panel can be
// partial (192-wide down projection), so zero both operands outside K.
template <bool ShortK>
__global__ void ExpertInt8(const signed char* a, const signed char* w,
                           const float* sa, const float* sw, const int* offsets,
                           BF* out, int channels, int width, int rows) {
  const int k = ShortK ? 192 : width;
  const int n = ShortK ? 4096 : channels;
  const int e = blockIdx.y;
  const int begin = offsets[e], end = offsets[e + 1];
  if (begin < 0 || begin >= end || end > rows) return;
  const int tid = threadIdx.x, r = tid / 8, col = blockIdx.x * 64;
  const int x = tid % 8 * 16;
  __shared__ __align__(256) signed char as[16][128];
  __shared__ __align__(256) signed char bs[64][128];
  namespace sq = mtmusa::sqmma;
  sq::sqmmadesc<sq::desc_a, signed char> da;
  sq::sqmmadesc<sq::desc_b, signed char> db;
  constexpr unsigned flags = (5u << 18) | (1u << 21);
  da.desc_ = (__cvta_generic_to_shared(as) & 0x3ffffu) | flags;
  db.desc_ = (__cvta_generic_to_shared(bs) & 0x3ffffu) | flags;
  using Shared = __attribute__((address_space(3))) void*;
  using Global = __attribute__((address_space(1))) const void*;
  for (int first = begin; first < end; first += 16) {
    int sum[8] = {};
    const int row = first + r;
    for (int i = 0; i < k; i += 128) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const auto addr = __cvta_generic_to_shared(&bs[r + 16 * j][x]);
        auto* dst = __cvta_shared_to_generic(addr ^ ((addr >> 4) & 0xf0));
        if (x + i < k) {
          const auto src = w + (size_t(e) * n + col + r + 16 * j) * k + i + x;
          __musa_memcpy_g2s((Shared)dst, (Global)src, 16, 128);
        } else {
          *static_cast<uint4*>(dst) = uint4{};
        }
      }
      const auto addr = __cvta_generic_to_shared(&as[r][x]);
      *static_cast<uint4*>(
          __cvta_shared_to_generic(addr ^ ((addr >> 4) & 0xf0))) =
          (row < end && x + i < k)
              ? *reinterpret_cast<const uint4*>(a + row * k + i + x)
              : uint4{};
      __musa_memcpy_g2s_wait();
      __syncthreads();
      sq::fragment<sq::accumulator, 16, 64, 128, int> dot{};
      sq::mma_sync(dot, da, db, dot, sq::mem_row_major, sq::mem_col_major,
                   sq::positive, sq::positive, sq::init_none, false);
      __musa_tce_commit_group();
      __musa_tce_wait_group(0);
#pragma unroll
      for (int j = 0; j < 8; ++j) sum[j] += dot.x[j];
      __syncthreads();
    }
    if (row < end) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int c = col + tid % 8 + (j % 2) * 8 + (j / 2) * 16;
        out[row * n + c] =
            __float2bfloat16_rn(sum[j] * sa[row] * sw[e * n + c]);
      }
    }
  }
}
// For short route lists the 16-row matrix tiles leave most rows idle.
// Use independent packed dot products for the 128-expert TP8 geometry.
template <int N, int K, int Lanes>
__global__ void RouteDot(const int4* a, const int4* w, const float* sa,
                         const float* sw, const int* offsets, BF* out) {
  const int row = blockIdx.y;
  const int col = (blockIdx.x * blockDim.x + threadIdx.x) / Lanes;
  const int lane = threadIdx.x % Lanes;
  if (row >= offsets[128]) return;
  int lo = 0;
#pragma unroll
  for (int step = 64; step; step /= 2)
    if (offsets[lo + step] <= row) lo += step;
  const int channel = lo * N + col;
  int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
  for (int j = lane; j < K / 16; j += Lanes) {
    int4 x = a[row * (K / 16) + j], y = w[channel * (K / 16) + j];
    s0 = __dp4a(x.x, y.x, s0);
    s1 = __dp4a(x.y, y.y, s1);
    s2 = __dp4a(x.z, y.z, s2);
    s3 = __dp4a(x.w, y.w, s3);
  }
  int sum = s0 + s1 + s2 + s3;
#pragma unroll
  for (int step = Lanes / 2; step; step /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, step, Lanes);
  if (!lane)
    out[row * N + col] = __float2bfloat16_rn(sum * sa[row] * sw[channel]);
}
__global__ void Project(const int4* a, const int4* b, const float* sa,
                        const float* sb, const int* offsets, BF* out,
                        int groups, int n, int k) {
  const int row = blockIdx.y, col = blockIdx.x * 8 + threadIdx.x / 32,
            lane = threadIdx.x % 32;
  if (col >= n || row >= offsets[groups]) return;
  int lo = 0, hi = groups;
  while (lo < hi) {
    int mid = (lo + hi) / 2;
    if (row < offsets[mid + 1])
      hi = mid;
    else
      lo = mid + 1;
  }
  if (lo == groups) return;
  const int channel = lo * n + col;
  int sum = 0;
  for (int j = lane; j < k; j += 32) {
    int4 x = a[row * k + j], w = b[size_t(channel) * k + j];
    sum = __dp4a(x.x, w.x, sum);
    sum = __dp4a(x.y, w.y, sum);
    sum = __dp4a(x.z, w.z, sum);
    sum = __dp4a(x.w, w.w, sum);
  }
  for (int step = 16; step; step /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, step);
  if (!lane)
    out[row * n + col] = __float2bfloat16_rn(sum * sa[row] * sb[channel]);
}
}  // namespace
void Operator<GroupedInt8ScaledMm, Device::Type::kMoore>::operator()(
    Tensor a, Tensor b, Tensor sa, Tensor sb, std::optional<Tensor> offsets,
    std::optional<int64_t> max_m, Tensor out) const {
  if (!supports(a, b, sa, sb, offsets, max_m, out))
    throw std::invalid_argument(
        "Unsupported Moore GroupedInt8ScaledMm inputs.");
  const auto stream = static_cast<musaStream_t>(stream_);
  if (b.size(0) == 128 &&
      ((a.size(0) <= 32 && b.size(1) == 384 && b.size(2) == 4096) ||
       (a.size(0) <= 8 && b.size(1) == 4096 && b.size(2) == 192))) {
    auto run = [&](auto n, auto k, auto lanes) {
      RouteDot<decltype(n)::value, decltype(k)::value, decltype(lanes)::value>
          <<<dim3(n * lanes / 128, a.size(0)), 128, 0, stream>>>(
              static_cast<const int4*>(a.data()),
              static_cast<const int4*>(b.data()),
              static_cast<const float*>(sa.data()),
              static_cast<const float*>(sb.data()),
              static_cast<const int*>(offsets->data()),
              static_cast<BF*>(out.data()));
    };
    using Width = std::integral_constant<int, 4096>;
    if (b.size(1) == 384)
      run(std::integral_constant<int, 384>{}, Width{},
          std::integral_constant<int, 16>{});
    else
      run(Width{}, std::integral_constant<int, 192>{},
          std::integral_constant<int, 4>{});
    const auto status = musaGetLastError();
    if (status != musaSuccess)
      throw std::runtime_error(musaGetErrorString(status));
    return;
  }
  if (b.size(0) == 128 && ((b.size(1) == 384 && b.size(2) == 4096) ||
                           (b.size(1) == 4096 && b.size(2) == 192))) {
    // Specialize the two-panel down projection. The long gate/up
    // projection uses the original loop to keep register pressure low.
    auto launch = [&](auto short_k) {
      ExpertInt8<decltype(short_k)::value>
          <<<dim3(b.size(1) / 64, b.size(0)), 128, 0, stream>>>(
              static_cast<const signed char*>(a.data()),
              static_cast<const signed char*>(b.data()),
              static_cast<const float*>(sa.data()),
              static_cast<const float*>(sb.data()),
              static_cast<const int*>(offsets->data()),
              static_cast<BF*>(out.data()), b.size(1), b.size(2), a.size(0));
    };
    if (b.size(2) == 192 && a.size(0) > 32)
      launch(std::true_type{});
    else
      launch(std::false_type{});
    const auto status = musaGetLastError();
    if (status != musaSuccess)
      throw std::runtime_error(musaGetErrorString(status));
    return;
  }
  Project<<<dim3((b.size(1) + 7) / 8, a.size(0)), 256, 0, stream>>>(
      static_cast<const int4*>(a.data()), static_cast<const int4*>(b.data()),
      static_cast<const float*>(sa.data()),
      static_cast<const float*>(sb.data()),
      static_cast<const int*>(offsets->data()), static_cast<BF*>(out.data()),
      b.size(0), b.size(1), b.size(2) / 16);
  const auto status = musaGetLastError();
  if (status != musaSuccess)
    throw std::runtime_error(musaGetErrorString(status));
}
}  // namespace infini::ops
