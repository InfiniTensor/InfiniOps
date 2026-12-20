#include <musa_runtime.h>
#include <sqmma.h>

#include <type_traits>

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/ops/grouped_int8_scaled_mm/kernel.h"
#include "native/cuda/moore/ops/moe_grouped_matmul/kernel.h"

namespace infini::ops {
namespace {
using BF = __mt_bfloat16;
// Process a compact expert interval in 16-row tiles. The final K panel can be
// partial (192-wide down projection), so zero both operands outside K.
template <int Split, bool Ends = false>
__global__ void ExpertInt8(const signed char* a, const signed char* w,
                           const float* sa, const float* sw, const int* offsets,
                           BF* out, int channels, int width, int rows,
                           int* partial = nullptr) {
  const int k = Split > 1 ? 4096 : width;
  const int n = Split > 1 ? 384 : channels;
  const int e = blockIdx.y;
  const int begin = Ends && !e ? 0 : offsets[e - int(Ends)],
            end = offsets[e + 1 - int(Ends)];
  if (begin < 0 || begin >= end || end > rows) return;
  const int tid = threadIdx.x, r = tid / 8,
            col = (Split > 1 ? blockIdx.x % 6 : blockIdx.x) * 64;
  const int split = Split > 1 ? blockIdx.x / 6 : 0;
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
#pragma unroll 1
    for (int i = split * (k / Split); i < (split + 1) * (k / Split); i += 128) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const auto addr = __cvta_generic_to_shared(&bs[r + 16 * j][x]);
        auto* dst = __cvta_shared_to_generic(addr ^ ((addr >> 4) & 0xf0));
        if (Split > 1 || x + i < k) {
          const auto src = w + (size_t(e) * n + col + r + 16 * j) * k + i + x;
          __musa_memcpy_g2s((Shared)dst, (Global)src, 16, 128);
        } else {
          *static_cast<uint4*>(dst) = uint4{};
        }
      }
      const auto addr = __cvta_generic_to_shared(&as[r][x]);
      *static_cast<uint4*>(
          __cvta_shared_to_generic(addr ^ ((addr >> 4) & 0xf0))) =
          (row < end && (Split > 1 || x + i < k))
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
        if constexpr (Split > 1)
          partial[(row * Split + split) * n + c] = sum[j];
        else
          out[row * n + c] =
              __float2bfloat16_rn(sum[j] * sa[row] * sw[e * n + c]);
      }
    }
  }
}
// Load the 192-channel down projection in a single pass. Both SQMMA
// descriptors keep a 128-byte stride. The second reads just 64 bytes.
template <bool Ends = false>
__global__ void Down192(const signed char* a, const signed char* w,
                        const float* sa, const float* sw, const int* o, BF* out,
                        int rows) {
  int e = blockIdx.y, begin = Ends && !e ? 0 : o[e - int(Ends)],
      end = o[e + 1 - int(Ends)];
  if (begin < 0 || begin >= end || end > rows) return;
  int tid = threadIdx.x, r = tid / 8, x = tid % 8 * 16, col = blockIdx.x * 64;
  __shared__ __align__(256) signed char as[2][16][128], bs[2][64][128];
  namespace sq = mtmusa::sqmma;
  sq::sqmmadesc<sq::desc_a, signed char> da[2];
  sq::sqmmadesc<sq::desc_b, signed char> db[2];
  constexpr unsigned flags = (5u << 18) | (1u << 21);
  using Shared = __attribute__((address_space(3))) void*;
  using Global = __attribute__((address_space(1))) const void*;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    da[i].desc_ = (__cvta_generic_to_shared(as[i]) & 0x3ffffu) | flags;
    db[i].desc_ = (__cvta_generic_to_shared(bs[i]) & 0x3ffffu) | flags;
  }
  for (int first = begin; first < end; first += 16) {
#pragma unroll
    for (int side = 0; side < 2; side++) {
      int y = side ? tid / 4 : r, z = side ? tid % 4 * 16 : x;
#pragma unroll
      for (int j = 0; j < (side ? 2 : 4); j++) {
        int m = y + j * (side ? 32 : 16);
        auto bb = __cvta_generic_to_shared(&bs[side][m][z]);
        __musa_memcpy_g2s(
            (Shared)__cvta_shared_to_generic(bb ^ ((bb >> 4) & 0xf0)),
            (Global)(w + ((e * 4096 + col + m) * 192 + side * 128 + z)), 16,
            128);
      }
      if (y < 16) {
        auto aa = __cvta_generic_to_shared(&as[side][y][z]);
        auto* dst = __cvta_shared_to_generic(aa ^ ((aa >> 4) & 0xf0));
        const auto src = a + min(first + y, end - 1) * 192 + side * 128 + z;
        *static_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
      }
    }
    __musa_memcpy_g2s_wait();
    __syncthreads();
    sq::fragment<sq::accumulator, 16, 64, 128, int> big{};
    sq::fragment<sq::accumulator, 16, 64, 64, int> small{};
    sq::mma_sync(big, da[0], db[0], big, sq::mem_row_major, sq::mem_col_major,
                 sq::positive, sq::positive, sq::init_none, false);
    sq::mma_sync(small, da[1], db[1], small, sq::mem_row_major,
                 sq::mem_col_major, sq::positive, sq::positive, sq::init_none,
                 false);
    __musa_tce_commit_group();
    __musa_tce_wait_group(0);
    int row = first + r;
    if (row < end) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        int c = col + tid % 8 + 8 * j;
        out[row * 4096 + c] = __float2bfloat16_rn((big.x[j] + small.x[j]) *
                                                  sa[row] * sw[e * 4096 + c]);
      }
    }
    __syncthreads();
  }
}
// Apply scales only after the exact INT32 reduction.
template <int Split, bool Ends = false>
__global__ void Merge(const int* part, const float* sa, const float* sw,
                      const int* offsets, BF* out) {
  int row = blockIdx.x, c = threadIdx.x;
  if (row >= offsets[128 - int(Ends)]) return;
  int lo = 0;
#pragma unroll
  for (int step = 64; step; step /= 2)
    if (offsets[lo + step - int(Ends)] <= row) lo += step;
  int sum = 0;
#pragma unroll
  for (int i = 0; i < Split; i++) sum += part[(row * Split + i) * 384 + c];
  out[row * 384 + c] = __float2bfloat16_rn(sum * sa[row] * sw[lo * 384 + c]);
}

// Pack (expert, first row) into a device-resident panel list. At most
// 128 partial panels supplement the full 64-row panels.
__global__ void Plan(const int* offsets, int* plan, int rows) {
  __shared__ int count;
  const int e = threadIdx.x;
  if (!e) count = 0;
  __syncthreads();
  int lo = offsets[e], hi = offsets[e + 1];
  if (lo >= 0 && hi > lo && hi <= rows) {
    int tiles = (hi - lo + 63) / 64;
    int base = atomicAdd(&count, tiles);
    for (int j = 0; j < tiles; j++)
      plan[1 + base + j] = (e << 16) | (lo + j * 64);
  }
  __syncthreads();
  if (!e) plan[0] = count;
}

template <int N, int K>
__global__ void WideInt8(const signed char* a, const signed char* w,
                         const float* sa, const float* sw, const int* offsets,
                         BF* out, const int* plan) {
  const int panel = blockIdx.x / (N / 64);
  if (panel >= plan[0]) return;
  const int item = plan[1 + panel], e = item >> 16, first = item & 65535;
  const int col = blockIdx.x % (N / 64) * 64, end = offsets[e + 1];
  const int tid = threadIdx.x, r = tid / 8, lane = tid % 8, x = lane * 16;
  __shared__ __align__(256) signed char as[64][128], bs[64][128];
  namespace sq = mtmusa::sqmma;
  sq::sqmmadesc<sq::desc_a, signed char> da;
  sq::sqmmadesc<sq::desc_b, signed char> db;
  constexpr unsigned flags = (5u << 18) | (1u << 21);
  da.desc_ = (__cvta_generic_to_shared(as) & 0x3ffffu) | flags;
  db.desc_ = (__cvta_generic_to_shared(bs) & 0x3ffffu) | flags;
  using Shared = __attribute__((address_space(3))) void*;
  using Global = __attribute__((address_space(1))) const void*;
  using Frag = sq::fragment<sq::accumulator, 64, 64, 128, int>;
  int sum[32] = {};
#pragma unroll 1
  for (int i = 0; i < K; i += 128) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int m = r + 16 * j;
      auto aa = __cvta_generic_to_shared(&as[m][x]);
      auto bb = __cvta_generic_to_shared(&bs[m][x]);
      auto* adst = __cvta_shared_to_generic(aa ^ ((aa >> 4) & 0xf0));
      auto* bdst = __cvta_shared_to_generic(bb ^ ((bb >> 4) & 0xf0));
      if (K % 128 == 0 || i + x < K) {
        __musa_memcpy_g2s((Shared)adst,
                          (Global)(a + min(first + m, end - 1) * K + i + x), 16,
                          128);
        __musa_memcpy_g2s((Shared)bdst,
                          (Global)(w + (e * N + col + m) * K + i + x), 16, 128);
      } else {
        *static_cast<uint4*>(adst) = uint4{};
        *static_cast<uint4*>(bdst) = uint4{};
      }
    }
    __musa_memcpy_g2s_wait();
    __syncthreads();
    Frag dot{};
    sq::mma_sync(dot, da, db, dot, sq::mem_row_major, sq::mem_col_major,
                 sq::positive, sq::positive, sq::init_none, false);
    __musa_tce_commit_group();
    __musa_tce_wait_group(0);
#pragma unroll
    for (int j = 0; j < 32; j++) sum[j] += dot.x[j];
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < 4; m++) {
    int row = first + r + 16 * m;
    if (row < end) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        int c = col + lane + 8 * j;
        out[row * N + c] =
            __float2bfloat16_rn(sum[m * 8 + j] * sa[row] * sw[e * N + c]);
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
  // Standalone callers without a workspace use the unsplit tiled kernel.
  if (bytes_ && (workspace_ || workspace_size_in_bytes_)) {
    if (!workspace_ || workspace_size_in_bytes_ < bytes_ ||
        reinterpret_cast<uintptr_t>(workspace_) % alignof(int))
      throw std::invalid_argument("Missing Moore grouped INT8 workspace");
    auto* p = static_cast<int*>(workspace_);
    auto* x = static_cast<const signed char*>(a.data());
    auto* w = static_cast<const signed char*>(b.data());
    auto* sx = static_cast<const float*>(sa.data());
    auto* sw = static_cast<const float*>(sb.data());
    auto* scan = static_cast<const int*>(offsets->data());
    auto* dst = static_cast<BF*>(out.data());
    int rows = a.size(0);
    if (rows <= 256) {
      ExpertInt8<kSplit><<<dim3(6 * kSplit, 128), 128, 0, stream>>>(
          x, w, sx, sw, scan, dst, 384, 4096, rows, p);
      Merge<kSplit><<<rows, 384, 0, stream>>>(p, sx, sw, scan, dst);
    } else {
      Plan<<<1, 128, 0, stream>>>(scan, p, rows);
      int blocks = (128 + (rows + 63) / 64) * (b.size(1) / 64);
      if (b.size(1) == 384)
        WideInt8<384, 4096>
            <<<blocks, 128, 0, stream>>>(x, w, sx, sw, scan, dst, p);
      else
        WideInt8<4096, 192>
            <<<blocks, 128, 0, stream>>>(x, w, sx, sw, scan, dst, p);
    }
    const auto status = musaGetLastError();
    if (status != musaSuccess)
      throw std::runtime_error(musaGetErrorString(status));
    return;
  }
  if (b.size(0) == 128 &&
      ((a.size(0) <= 8 && b.size(1) == 384 && b.size(2) == 4096) ||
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
    auto* x = static_cast<const signed char*>(a.data());
    auto* w = static_cast<const signed char*>(b.data());
    auto* sx = static_cast<const float*>(sa.data());
    auto* sw = static_cast<const float*>(sb.data());
    auto* scan = static_cast<const int*>(offsets->data());
    auto* dst = static_cast<BF*>(out.data());
    if (b.size(2) == 192 && a.size(0) > 32)
      Down192<><<<dim3(64, 128), 128, 0, stream>>>(x, w, sx, sw, scan, dst,
                                                   a.size(0));
    else
      ExpertInt8<1><<<dim3(b.size(1) / 64, 128), 128, 0, stream>>>(
          x, w, sx, sw, scan, dst, b.size(1), b.size(2), a.size(0));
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

// Reuse the same INT32 reduction and scaling order for cumulative ends.
// No leading zero tensor or extra fill kernel is needed in the decode graph.
void Operator<MoeGroupedMatmul, Device::Type::kMoore>::operator()(
    Tensor a, Tensor b, std::optional<Tensor> sb, std::optional<Tensor> sa,
    Tensor ends, int64_t type, Tensor out) const {
  if (!supports(a, b, sb, sa, ends, type, out))
    throw std::invalid_argument("Unsupported Moore grouped matmul");
  const auto stream = static_cast<musaStream_t>(stream_);
  auto* x = static_cast<const signed char*>(a.data());
  auto* w = static_cast<const signed char*>(b.data());
  auto* sx = static_cast<const float*>(sa->data());
  auto* sw = static_cast<const float*>(sb->data());
  auto* scan = static_cast<const int*>(ends.data());
  auto* dst = static_cast<BF*>(out.data());
  const int rows = a.size(0);
  if (b.size(1) == 384 && workspace_ && workspace_size_in_bytes_ >= bytes_ &&
      reinterpret_cast<uintptr_t>(workspace_) % 4 == 0) {
    auto* part = static_cast<int*>(workspace_);
    ExpertInt8<8, true><<<dim3(48, 128), 128, 0, stream>>>(
        x, w, sx, sw, scan, dst, 384, 4096, rows, part);
    Merge<8, true><<<rows, 384, 0, stream>>>(part, sx, sw, scan, dst);
  } else if (b.size(2) == 192 && rows > 32) {
    Down192<true>
        <<<dim3(64, 128), 128, 0, stream>>>(x, w, sx, sw, scan, dst, rows);
  } else {
    ExpertInt8<1, true><<<dim3(b.size(1) / 64, 128), 128, 0, stream>>>(
        x, w, sx, sw, scan, dst, b.size(1), b.size(2), rows);
  }
  const auto status = musaGetLastError();
  if (status != musaSuccess)
    throw std::runtime_error(musaGetErrorString(status));
}
}  // namespace infini::ops
