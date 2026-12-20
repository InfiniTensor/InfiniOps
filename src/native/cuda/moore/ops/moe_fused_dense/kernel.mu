#include <mudnn_xmma.h>
#include <musa_runtime.h>
#include <sqmma.h>

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/ops/moe_fused_dense/kernel.h"
#include "native/cuda/moore/polyfills.cuh"
#include "native/cuda/ops/silu_and_mul/kernel.cuh"

namespace infini::ops {
namespace {

namespace dnn = musa::dnn;
constexpr auto kDevice = Device::Type::kMoore;
constexpr int kThreads = 256;

void Check(musaError_t status) {
  if (status != musaSuccess)
    throw std::runtime_error(musaGetErrorString(status));
}

void Check(dnn::Status status) {
  if (status != dnn::Status::SUCCESS) {
    throw std::runtime_error("Moore MoeFusedDense muDNN error " +
                             std::to_string(int(status)));
  }
}

size_t Aligned(size_t bytes) { return (bytes + 255) & ~size_t{255}; }

// Decode directly from device route IDs. Each subgroup computes one output
// channel, keeping the input vector in registers across the two gate products.
using BF = __mt_bfloat16;

// Each 16-row, 64-channel tile reuses one expert weight panel. Accumulate
// the K tiles in FP32 and scatter only valid routes in original token order.

template <int Split>
__global__ void ExpertTile(const BF* a, const BF* w, const int* sorted,
                           const int* experts, const int* total, void* out,
                           int routes, int max_tiles) {
  constexpr int n = Split == 1 ? 4096 : 384;
  constexpr int k = Split == 1 ? 192 : 4096;
  constexpr int groups = 128;
  constexpr int topk = Split == 1 ? 1 : 8;
  constexpr int cells = Split * (n / 64);
  // Interleave pairs of gate panels while keeping adjacent column tiles
  // on the same K split. The down projection uses one panel per group.
  constexpr int group = Split == 1 ? 1 : 2;
  const int first = blockIdx.x / (cells * group) * group + blockIdx.x % group;
  const int cell = (blockIdx.x / group) % cells;
  const int col = cell % (n / 64) * 64;
  const int split = cell / (n / 64);
  const int count = min(*total / 16, max_tiles);
  for (int tile = first; tile < count; tile += gridDim.x / cells) {
    const int expert = experts[tile];
    if (expert < 0 || expert >= groups) continue;
    const int tid = threadIdx.x;
    const int ar = tid / 8, ac = tid % 8 * 8;
    const int route = sorted[tile * 16 + ar];
    __shared__ __align__(256) BF sa[16][64];
    __shared__ __align__(256) BF sb[64][64];
    namespace sq = mtmusa::sqmma;
    sq::sqmmadesc<sq::desc_a, BF> da;
    sq::sqmmadesc<sq::desc_b, BF> db;
    constexpr unsigned flags = (5u << 18) | (1u << 21);
    da.desc_ = (__cvta_generic_to_shared(sa) & 0x3ffffu) | flags;
    db.desc_ = (__cvta_generic_to_shared(sb) & 0x3ffffu) | flags;
    using Shared = __attribute__((address_space(3))) void*;
    using Global = __attribute__((address_space(1))) const void*;
    float accum[8] = {};
    const BF* base = w + (size_t(expert) * n + col + ar) * k + ac;
    const int begin = split * (k / Split);
#pragma unroll 1
    for (int i = begin; i < begin + k / Split; i += 64) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const auto addr = __cvta_generic_to_shared(&sb[ar + 16 * j][ac]);
        __musa_memcpy_g2s(
            (Shared)__cvta_shared_to_generic(addr ^ ((addr >> 4) & 0xf0)),
            (Global)(base + j * 16 * k + i), 16, 128);
      }
      const uint4 val = unsigned(route) < unsigned(routes)
                            ? *reinterpret_cast<const uint4*>(
                                  a + size_t(route / topk) * k + i + ac)
                            : uint4{0, 0, 0, 0};
      const auto addr = __cvta_generic_to_shared(&sa[ar][ac]);
      *static_cast<uint4*>(
          __cvta_shared_to_generic(addr ^ ((addr >> 4) & 0xf0))) = val;
      __musa_memcpy_g2s_wait();
      __syncthreads();
      sq::fragment<sq::accumulator, 16, 64, 64, float> acc{};
      sq::mma_sync(acc, da, db, acc, sq::mem_row_major, sq::mem_col_major,
                   sq::positive, sq::positive, sq::init_none, false);
      __musa_tce_commit_group();
      __musa_tce_wait_group(0);
#pragma unroll
      for (int j = 0; j < 8; ++j) accum[j] += acc.x[j];
      __syncthreads();
    }
    if (unsigned(route) < unsigned(routes)) {
      // Store the eight accumulator lanes together. The consumer restores
      // logical column order once, after the split or route reduction.
      if constexpr (Split > 1) {
        float* dst =
            static_cast<float*>(out) + (split * routes + route) * n + col + ac;
#pragma unroll
        for (int j = 0; j < 2; j++)
          reinterpret_cast<float4*>(dst)[j] =
              float4{accum[4 * j], accum[4 * j + 1], accum[4 * j + 2],
                     accum[4 * j + 3]};
      } else {
        uint4 value;
#pragma unroll
        for (int j = 0; j < 8; j++)
          reinterpret_cast<BF*>(&value)[j] = __float2bfloat16_rn(accum[j]);
        *reinterpret_cast<uint4*>(static_cast<BF*>(out) + route * n + col +
                                  ac) = value;
      }
    }
  }
}

// In each 64-column tile SQMMA lane l owns columns l+8*j.
__device__ __forceinline__ int LogicalColumn(int i) {
  return (i & ~63) + ((i & 7) << 3) + ((i >> 3) & 7);
}

// The partials alias the down-projection buffer. Consume them before
// launching that projection, rounding the two gate inputs as in SiluAndMul.
template <int Split>
__global__ void MergeGate(const float* partials, const int* ids, BF* act,
                          int routes) {
  constexpr int mid = 192;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= routes * mid) return;
  const int row = i / mid;
  if (unsigned(ids[row]) >= 128) return;
  const int col = row * mid * 2 + i % mid;
  float a = 0.f, b = 0.f;
#pragma unroll
  for (int j = 0; j < Split; ++j) {
    const int at = j * routes * 2 * mid + col;
    a += partials[at];
    b += partials[at + mid];
  }
  a = __bfloat162float(__float2bfloat16_rn(a));
  b = __bfloat162float(__float2bfloat16_rn(b));
  const float sigmoid = __frcp_rn(__fadd_rn(1.f, __expf(-a)));
  act[LogicalColumn(i)] =
      __float2bfloat16_rn(__fmul_rn(__fmul_rn(a, sigmoid), b));
}

template <bool Gate, int Lanes>
__global__ void RoutedGemv(const BF* input, const BF* weight, const int* ids,
                           BF* output, int experts, int topk, int k, int n) {
  const int route = blockIdx.y;
  const int expert = ids[route];
  const int col = (blockIdx.x * blockDim.x + threadIdx.x) / Lanes;
  const int lane = threadIdx.x % Lanes;
  if (col >= n) return;
  if (static_cast<unsigned>(expert) >= static_cast<unsigned>(experts)) {
    if (!lane) output[route * n + col] = __float2bfloat16_rn(0.f);
    return;
  }
  const BF* x = input + (Gate ? route / topk : route) * k;
  const BF* w = weight + (size_t(expert) * (Gate ? 2 : 1) * n + col) * k;
  float a = 0.f, b = 0.f;
  for (int i = lane * 8; i < k; i += Lanes * 8) {
    const int4 xv = *reinterpret_cast<const int4*>(x + i);
    const int4 av = *reinterpret_cast<const int4*>(w + i);
    int4 bv;
    if constexpr (Gate) bv = *reinterpret_cast<const int4*>(w + n * k + i);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float v = __bfloat162float(reinterpret_cast<const BF*>(&xv)[j]);
      a += v * __bfloat162float(reinterpret_cast<const BF*>(&av)[j]);
      if constexpr (Gate)
        b += v * __bfloat162float(reinterpret_cast<const BF*>(&bv)[j]);
    }
  }
#pragma unroll
  for (int step = Lanes / 2; step; step /= 2) {
    a += __shfl_down_sync(0xffffffff, a, step, Lanes);
    if constexpr (Gate) b += __shfl_down_sync(0xffffffff, b, step, Lanes);
  }
  if (!lane) {
    if constexpr (Gate) {
      a = __bfloat162float(__float2bfloat16_rn(a));
      b = __bfloat162float(__float2bfloat16_rn(b));
      a = a / (1.f + expf(-a)) * b;
    }
    output[route * n + col] = __float2bfloat16_rn(a);
  }
}

// One lane reduces the same channel across all eight routes. Unroll
// the independent reads, retaining the original FP32 summation order.
__global__ void ReduceQwen(const BF* result, const float* scores, BF* out,
                           const int* ids) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int base = blockIdx.y * 8;
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int r = base + i;
    if (unsigned(ids[r]) < 128)
      sum += scores[r] * __bfloat162float(result[r * 4096 + col]);
  }
  out[blockIdx.y * 4096 + LogicalColumn(col)] = __float2bfloat16_rn(sum);
}

// Contiguous prefill panels keep logical channel order. Read eight
// channels together, accumulating each route in the original FP32 order.
struct alignas(16) PanelPack {
  BF values[8];
};

__global__ void ReducePanels(const PanelPack* result, const float* scores,
                             BF* out, const int* ids) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int base = blockIdx.y * 8;
  float acc[8] = {};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (unsigned(ids[base + i]) >= 128) continue;
    const PanelPack v = result[(base + i) * 512 + col];
    const float score = scores[base + i];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] += score * __bfloat162float(v.values[j]);
  }
  PanelPack y;
#pragma unroll
  for (int j = 0; j < 8; ++j) y.values[j] = __float2bfloat16_rn(acc[j]);
  auto* dst = out + blockIdx.y * 4096 + col * 8;
  if (reinterpret_cast<uintptr_t>(dst) % 16 == 0)
    *reinterpret_cast<PanelPack*>(dst) = y;
  else {
#pragma unroll
    for (int j = 0; j < 8; ++j) dst[j] = y.values[j];
  }
}

__global__ void ReduceRoutes(const BF* result, const float* scores, BF* out,
                             int topk, int width, const int* ids, int experts) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  float sum = 0.f;
  for (int i = 0; i < topk; ++i) {
    const int r = blockIdx.y * topk + i;
    if (unsigned(ids[r]) >= unsigned(experts)) continue;
    sum += scores[r] * __bfloat162float(result[r * width + col]);
  }
  out[blockIdx.y * width + col] = __float2bfloat16_rn(sum);
}

// Pack consecutive blocks of one expert into 64-row panels. Both
// projections share this list. At most one entry per input block.
template <int Groups>
__global__ void Panels(const int* experts, const int* total, int* plan,
                       int blocks) {
  __shared__ int next;
  if (!threadIdx.x) next = 0;
  __syncthreads();
  int count = min(*total / 16, blocks);
  for (int t = threadIdx.x; t < count; t += blockDim.x) {
    int e = experts[t];
    if (unsigned(e) >= 128 || (t > 0 && experts[t - 1] == e)) continue;
    int end = t + 1;
    while (end < count && experts[end] == e) ++end;
    int slots = (end - t + Groups - 1) / Groups;
    int idx = atomicAdd(&next, slots);
    for (int i = 0; i < slots; i++) plan[1 + idx + i] = t + i * Groups;
  }
  __syncthreads();
  if (!threadIdx.x) plan[0] = next;
}

template <int N, int K, int TopK>
__global__ void WideTile(const BF* x, const BF* w, const int* sorted,
                         const int* experts, const int* total, BF* out,
                         int routes, int blocks, const int* plan) {
  constexpr int Cols = N / 64;
  const int panel = blockIdx.x / Cols;
  if (panel >= *plan) return;
  const int tile = plan[1 + panel];
  const int col = blockIdx.x % Cols * 64;
  const int count = min(*total / 16, blocks);
  if (tile >= count) return;
  const int e = experts[tile];
  if (unsigned(e) >= 128) return;
  const int tid = threadIdx.x, row = tid / 8, lane = tid % 8;
  int ids[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    bool valid = tile + j < count && experts[tile + j] == e;
    ids[j] = valid ? sorted[(tile + j) * 16 + row] : routes;
  }
  __shared__ __align__(256) BF a[64][64], b[64][64];
  namespace sq = mtmusa::sqmma;
  sq::sqmmadesc<sq::desc_a, BF> da;
  sq::sqmmadesc<sq::desc_b, BF> db;
  constexpr unsigned flags = (5u << 18) | (1u << 21);
  da.desc_ = (__cvta_generic_to_shared(a) & 0x3ffffu) | flags;
  db.desc_ = (__cvta_generic_to_shared(b) & 0x3ffffu) | flags;
  using Shared = __attribute__((address_space(3))) void*;
  using Global = __attribute__((address_space(1))) const void*;
  using Frag = sq::fragment<sq::accumulator, 64, 64, 64, float>;
  Frag accum{};
  const BF* base = w + (size_t(e) * N + col + row) * K + lane * 8;
#pragma unroll 1
  for (int i = 0; i < K; i += 64) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const auto aa = __cvta_generic_to_shared(&a[row + 16 * j][lane * 8]);
      const auto bb = __cvta_generic_to_shared(&b[row + 16 * j][lane * 8]);
      __musa_memcpy_g2s(
          (Shared)__cvta_shared_to_generic(bb ^ ((bb >> 4) & 0xf0)),
          (Global)(base + 16 * j * K + i), 16, 128);
      const auto src = unsigned(ids[j]) < unsigned(routes) ? ids[j] / TopK : 0;
      __musa_memcpy_g2s(
          (Shared)__cvta_shared_to_generic(aa ^ ((aa >> 4) & 0xf0)),
          (Global)(x + src * K + i + lane * 8), 16, 128);
    }
    __musa_memcpy_g2s_wait();
    __syncthreads();
    Frag dot{};
    sq::mma_sync(dot, da, db, dot, sq::mem_row_major, sq::mem_col_major,
                 sq::positive, sq::positive, sq::init_none, false);
    __musa_tce_commit_group();
    __musa_tce_wait_group(0);
    {
#pragma unroll
      for (int j = 0; j < 32; j++) accum.x[j] += dot.x[j];
    }
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const auto addr =
          __cvta_generic_to_shared(&a[row + 16 * m][lane + 8 * j]);
      *static_cast<BF*>(__cvta_shared_to_generic(addr ^ ((addr >> 4) & 0xf0))) =
          __float2bfloat16_rn(accum.x[m * 8 + j]);
    }
  }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    if (unsigned(ids[m]) >= unsigned(routes)) continue;
    const auto addr = __cvta_generic_to_shared(&a[row + 16 * m][lane * 8]);
    *reinterpret_cast<uint4*>(out + ids[m] * N + col + lane * 8) =
        *static_cast<uint4*>(
            __cvta_shared_to_generic(addr ^ ((addr >> 4) & 0xf0)));
  }
}
struct ExpertRows {
  size_t expert;
  size_t start;
  size_t count;
};

template <typename T>
__global__ void Pack(const T* hidden, const int32_t* sorted, T* packed,
                     int32_t* inverse, size_t routes, size_t topk,
                     size_t width) {
  const size_t row = blockIdx.x;
  const int32_t route = sorted[row];
  const bool valid = route >= 0 && size_t(route) < routes;
  if (valid && threadIdx.x == 0) inverse[route] = row;
  if (width % 8 == 0 && sizeof(T) == 2 &&
      (reinterpret_cast<uintptr_t>(hidden) % 16) == 0) {
    const size_t packs = width / 8;
    const size_t src = valid ? (size_t(route) / topk) * packs : 0;
    for (size_t col = threadIdx.x; col < packs; col += blockDim.x)
      reinterpret_cast<int4*>(packed)[row * packs + col] =
          valid ? reinterpret_cast<const int4*>(hidden)[src + col] : int4{};
    return;
  }
  for (size_t col = threadIdx.x; col < width; col += blockDim.x) {
    packed[row * width + col] =
        valid ? hidden[(size_t(route) / topk) * width + col] : T{};
  }
}

template <typename T>
__global__ void Combine(const T* packed, const int32_t* inverse,
                        const float* weights, T* output, size_t topk,
                        size_t width) {
  const size_t token = blockIdx.x;
  for (size_t col = threadIdx.x; col < width; col += blockDim.x) {
    float result = 0;
    for (size_t route = token * topk; route < (token + 1) * topk; ++route) {
      const auto row = inverse[route];
      if (row >= 0) {
        result += weights[route] * Caster<kDevice>::template Cast<float>(
                                       packed[row * width + col]);
      }
    }
    output[token * width + col] = Caster<kDevice>::template Cast<T>(result);
  }
}

template <typename T>
void Project(dnn::Handle& handle, const dnn::GroupedMatMul& gemm,
             const std::vector<ExpertRows>& groups, const T* input,
             const T* weight, const T* bias, T* output, int64_t in_width,
             int64_t out_width, dnn::Tensor::Type type) {
  std::vector<dnn::Tensor> a(groups.size()), b(groups.size()), c(groups.size());
  std::vector<dnn::Tensor> biases(bias ? groups.size() : 0);
  for (size_t i = 0; i < groups.size(); ++i) {
    const auto& group = groups[i];
    const auto rows = static_cast<int64_t>(group.count);
    a[i].SetType(type);
    a[i].SetAddr(const_cast<T*>(input + group.start * in_width));
    Check(a[i].SetNdInfo({rows, in_width}));
    b[i].SetType(type);
    b[i].SetAddr(const_cast<T*>(weight + group.expert * out_width * in_width));
    Check(b[i].SetNdInfo({out_width, in_width}));
    c[i].SetType(type);
    c[i].SetAddr(output + group.start * out_width);
    Check(c[i].SetNdInfo({rows, out_width}));
    if (bias) {
      biases[i].SetType(type);
      biases[i].SetAddr(const_cast<T*>(bias + group.expert * out_width));
      Check(biases[i].SetNdInfo({out_width}));
    }
  }
  if (bias) {
    Check(gemm.RunWithBiasAdd(handle, c.data(), a.data(), b.data(),
                              biases.data(), groups.size()));
  } else {
    Check(gemm.Run(handle, c.data(), a.data(), b.data(), groups.size()));
  }
}

}  // namespace

bool Operator<MoeFusedDense, Device::Type::kMoore>::capture_safe() const {
  const auto& x = metadata_[1];
  const auto m = metadata_[3].size(2);
  return !bias1_ && !bias2_ && x.dtype() == DataType::kBFloat16 &&
         metadata_[5].numel() <= 256 && x.size(1) % 16 == 0 && m % 8 == 0 &&
         x.size(1) <= 16384 && m <= 16384 &&
         (reinterpret_cast<uintptr_t>(x.data()) |
          reinterpret_cast<uintptr_t>(metadata_[2].data()) |
          reinterpret_cast<uintptr_t>(metadata_[3].data())) %
                 16 ==
             0;
}

size_t Operator<MoeFusedDense, Device::Type::kMoore>::workspace_size_in_bytes()
    const {
  const size_t rows = metadata_[6].numel();
  const size_t hidden = metadata_[1].size(1);
  const size_t intermediate = metadata_[3].size(2);
  const size_t element = metadata_[1].element_size();
  if (capture_safe())
    return 255 + Aligned(metadata_[5].numel() * (hidden + 3 * intermediate) *
                         element);
  return 255 + Aligned(metadata_[5].numel() * sizeof(int32_t)) +
         2 * Aligned(rows * hidden * element) +
         Aligned(rows * 2 * intermediate * element) +
         Aligned(rows * intermediate * element);
}

void Operator<MoeFusedDense, Device::Type::kMoore>::operator()(
    Tensor output, const Tensor hidden, const Tensor w13, const Tensor w2,
    const Tensor weights, const Tensor ids, const Tensor sorted,
    const Tensor experts, const Tensor total, size_t block_size,
    const std::optional<Tensor> bias1,
    const std::optional<Tensor> bias2) const {
  Invocation(output, hidden, w13, w2, weights, ids, sorted, experts, total,
             block_size, bias1, bias2);
  std::vector<Tensor> views{output, hidden, w13,     w2,   weights,
                            ids,    sorted, experts, total};
  if (bias1) views.push_back(*bias1);
  if (bias2) views.push_back(*bias2);
  // Runtime suballocations may start inside a larger device allocation.
  const auto base = reinterpret_cast<uintptr_t>(workspace_);
  const size_t padding = Aligned(base) - base;
  if (!workspace_ || workspace_size_in_bytes_ < workspace_size_in_bytes()) {
    throw std::invalid_argument(
        "MoeFusedDense requires a complete workspace lease.");
  }
  auto* scratch = reinterpret_cast<void*>(base + padding);
  moe_detail::Workspace(scratch, workspace_size_in_bytes_ - padding,
                        workspace_size_in_bytes() - 255, views);

  const auto stream = static_cast<musaStream_t>(stream_);
  if (capture_safe()) {
    moe_detail::Require((reinterpret_cast<uintptr_t>(hidden.data()) |
                         reinterpret_cast<uintptr_t>(w13.data()) |
                         reinterpret_cast<uintptr_t>(w2.data()) |
                         reinterpret_cast<uintptr_t>(scratch)) %
                            16 ==
                        0);
    const int h = hidden.size(1), m = w2.size(2), k = ids.size(1);
    const int routes = ids.numel(), e = w13.size(0);
    auto* act = static_cast<BF*>(scratch);
    auto* result = act + routes * m;
    auto* index = static_cast<const int*>(ids.data());
    if (routes >= 32 && h == 4096 && m == 192 && e == 128 && k == 8 &&
        block_size == 16) {
      const int tiles = std::min<size_t>(experts.numel(), sorted.numel() / 16);
      // A complete pair is needed for the gate grid stride. The kernel
      // checks the live panel count before reading an odd final panel.
      const int gate_tiles = std::min((tiles + 1) & ~1, 36);
      const int down_tiles = std::min(tiles, 28);
      const auto* order = static_cast<const int*>(sorted.data());
      const auto* groups = static_cast<const int*>(experts.data());
      const auto* count = static_cast<const int*>(total.data());
      {
        constexpr int split = 4;
        static_assert(split * 384 * sizeof(float) <= 4096 * sizeof(BF));
        ExpertTile<split><<<gate_tiles*(2 * m / 64) * split, 128, 0, stream>>>(
            static_cast<const BF*>(hidden.data()),
            static_cast<const BF*>(w13.data()), order, groups, count, result,
            routes, tiles);
        MergeGate<split><<<(routes * m + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<float*>(result), index, act, routes);
      }
      ExpertTile<1><<<down_tiles*(h / 64), 128, 0, stream>>>(
          act, static_cast<const BF*>(w2.data()), order, groups, count, result,
          routes, tiles);
      ReduceQwen<<<dim3(16, hidden.size(0)), 256, 0, stream>>>(
          result, static_cast<const float*>(weights.data()),
          static_cast<BF*>(output.data()), index);
      Check(musaGetLastError());
      return;
    } else {
      RoutedGemv<true, 32><<<dim3(m / 8, routes), 256, 0, stream>>>(
          static_cast<const BF*>(hidden.data()),
          static_cast<const BF*>(w13.data()), index, act, e, k, h, m);
      RoutedGemv<false, 8><<<dim3((h + 31) / 32, routes), 256, 0, stream>>>(
          act, static_cast<const BF*>(w2.data()), index, result, e, k, m, h);
    }
    ReduceRoutes<<<dim3((h + 255) / 256, hidden.size(0)), 256, 0, stream>>>(
        result, static_cast<const float*>(weights.data()),
        static_cast<BF*>(output.data()), k, h, index, e);
    Check(musaGetLastError());
    return;
  }

  // Prefill uses a device-only expert schedule. Sorted 16-row blocks
  // feed 64-row SQMMA panels without materializing replicated inputs.
  if (!bias1 && !bias2 && hidden.dtype() == DataType::kBFloat16 &&
      block_size == 16 && ids.numel() > 256 && ids.numel() <= 131072 &&
      ids.size(1) == 8 && hidden.size(1) == 4096 && w2.size(2) == 192 &&
      w13.size(0) == 128 &&
      ((reinterpret_cast<uintptr_t>(hidden.data()) |
        reinterpret_cast<uintptr_t>(w13.data()) |
        reinterpret_cast<uintptr_t>(w2.data())) %
           16 ==
       0)) {
    const int routes = ids.numel();
    const int tiles = std::min<size_t>(experts.numel(), sorted.numel() / 16);
    const auto* order = static_cast<const int*>(sorted.data());
    const auto* groups = static_cast<const int*>(experts.data());
    const auto* count = static_cast<const int*>(total.data());
    auto* gate = static_cast<BF*>(scratch);
    auto* act = gate + routes * 384;
    auto* result = act + routes * 192;
    // The second hidden-sized legacy packing buffer has ample space
    // for one 32-bit index per 16-row block and the panel count.
    auto* plan = reinterpret_cast<int*>(result + size_t(routes) * 4096);
    // Each panel consumes at least one 16-row block. Reserve one CTA
    // per possible panel and column so fragmented expert schedules do not
    // require a second pass through the same shared-memory buffers.
    const int panels = tiles;
    Panels<4><<<1, 256, 0, stream>>>(groups, count, plan, tiles);
    Check(musaMemsetAsync(gate, 0, routes * 384 * sizeof(BF), stream));
    WideTile<384, 4096, 8><<<panels * 6, 128, 0, stream>>>(
        static_cast<const BF*>(hidden.data()),
        static_cast<const BF*>(w13.data()), order, groups, count, gate, routes,
        tiles, plan);
    using Pack8 = detail::SiluBf16Pack<BF>;
    // One warp handles one 192-channel gate/up pair. Split the launch
    // when the number of routes exceeds the grid Y limit.
    for (int start = 0; start < routes; start += 65535) {
      const int count = std::min(65535, routes - start);
      detail::SiluAndMulPackedBf16<kDevice, BF, 32>
          <<<dim3(1, count), 32, 0, stream>>>(
              reinterpret_cast<const Pack8*>(gate + start * 384),
              reinterpret_cast<Pack8*>(act + start * 192), 24);
    }
    WideTile<4096, 192, 1><<<panels * 64, 128, 0, stream>>>(
        act, static_cast<const BF*>(w2.data()), order, groups, count, result,
        routes, tiles, plan);
    ReducePanels<<<dim3(2, hidden.size(0)), 256, 0, stream>>>(
        reinterpret_cast<const PanelPack*>(result),
        static_cast<const float*>(weights.data()),
        static_cast<BF*>(output.data()), static_cast<const int*>(ids.data()));
    Check(musaGetLastError());
    return;
  }

  // GroupedMatMul takes host-side matrix descriptors of the aligned routes.
  int32_t aligned_rows;
  std::vector<int32_t> block_experts(experts.numel());
  Check(musaMemcpyAsync(&aligned_rows, total.data(), sizeof(aligned_rows),
                        musaMemcpyDeviceToHost, stream));
  Check(musaMemcpyAsync(block_experts.data(), experts.data(),
                        block_experts.size() * sizeof(int32_t),
                        musaMemcpyDeviceToHost, stream));
  Check(musaStreamSynchronize(stream));
  moe_detail::Require(
      aligned_rows >= 0 && size_t(aligned_rows) <= sorted.numel() &&
      size_t(aligned_rows) % block_size == 0 &&
      size_t(aligned_rows) / block_size <= block_experts.size());

  std::vector<ExpertRows> groups;
  for (size_t row = 0; row < size_t(aligned_rows); row += block_size) {
    const auto expert = block_experts[row / block_size];
    moe_detail::Require(expert >= 0 && size_t(expert) < w13.size(0));
    if (!groups.empty() && groups.back().expert == size_t(expert)) {
      groups.back().count += block_size;
    } else {
      groups.push_back({size_t(expert), row, block_size});
    }
  }

  const size_t routes = ids.numel();
  const size_t topk = ids.size(1);
  const size_t width = hidden.size(1);
  const size_t mid = w2.size(2);
  auto* inverse = static_cast<int32_t*>(scratch);
  Check(musaMemsetAsync(inverse, 0xff, routes * sizeof(int32_t), stream));

  DispatchFunc<ReducedFloatTypes>(
      hidden.dtype(),
      [&](auto tag) {
        using T = TypeMapType<kDevice, decltype(tag)::value>;
        auto* packed = reinterpret_cast<T*>(static_cast<char*>(scratch) +
                                            Aligned(routes * sizeof(int32_t)));
        const auto rows = sorted.numel();
        auto* gate_up = packed + Aligned(rows * width * sizeof(T)) / sizeof(T);
        auto* activated =
            gate_up + Aligned(rows * 2 * mid * sizeof(T)) / sizeof(T);
        auto* result = activated + Aligned(rows * mid * sizeof(T)) / sizeof(T);

        if (!groups.empty()) {
          Pack<<<aligned_rows, kThreads, 0, stream>>>(
              static_cast<const T*>(hidden.data()),
              static_cast<const int32_t*>(sorted.data()), packed, inverse,
              routes, topk, width);
          dnn::Handle handle(hidden.device().index());
          Check(handle.SetStream(stream));
          dnn::GroupedMatMul gemm;
          Check(gemm.SetComputeMode(dnn::GroupedMatMul::ComputeMode::TENSOR));
          Check(gemm.SetTranspose(false, true));
          Check(gemm.SetAlpha(1));
          Check(gemm.SetBeta(0));
          Check(gemm.SetGamma(1));
          const auto type = hidden.dtype() == DataType::kBFloat16
                                ? dnn::Tensor::Type::BFLOAT16
                                : dnn::Tensor::Type::HALF;
          Project(handle, gemm, groups, packed,
                  static_cast<const T*>(w13.data()),
                  bias1 ? static_cast<const T*>(bias1->data()) : nullptr,
                  gate_up, width, 2 * mid, type);
          const size_t activation_count = aligned_rows * mid;
          SiluAndMulKernel<kDevice, T, kThreads>
              <<<(activation_count + kThreads - 1) / kThreads, kThreads, 0,
                 stream>>>(activated, gate_up, nullptr, nullptr, nullptr,
                           nullptr, activation_count, 2, mid, true, true);
          Project(handle, gemm, groups, activated,
                  static_cast<const T*>(w2.data()),
                  bias2 ? static_cast<const T*>(bias2->data()) : nullptr,
                  result, mid, width, type);
        }
        Combine<<<output.size(0), kThreads, 0, stream>>>(
            result, inverse, static_cast<const float*>(weights.data()),
            static_cast<T*>(output.data()), topk, width);
      },
      "Moore MoeFusedDense");
  Check(musaGetLastError());
}

}  // namespace infini::ops
