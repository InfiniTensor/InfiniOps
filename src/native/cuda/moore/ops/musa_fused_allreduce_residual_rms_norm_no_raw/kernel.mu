#include <cub/warp/warp_reduce.cuh>

#include "base/musa_fused_allreduce_residual_rms_norm_no_raw.h"
#include "native/cuda/moore/collective_peer.cuh"

namespace infini::ops::peer_rms {
namespace {
using BF = __mt_bfloat16;
struct alignas(16) Pack {
  BF values[8];
};
static_assert(sizeof(moore_peer::Signal) == kSignalWords * sizeof(int32_t));
__device__ Pack Sum(const moore_peer::Pointers& p, int column) {
  float sum[8] = {};
#pragma unroll
  for (int rank = 0; rank < 8; ++rank) {
    auto x = static_cast<const Pack*>(p.input[rank])[column];
#pragma unroll
    for (int j = 0; j < 8; ++j) sum[j] += float(x.values[j]);
  }
  Pack result;
#pragma unroll
  for (int j = 0; j < 8; ++j) result.values[j] = __float2bfloat16_rn(sum[j]);
  return result;
}

template <bool DeferRelease, bool Tile>
__global__ void ReduceNorm(moore_peer::Pointers p, int rank,
                           const Pack* residual, const Pack* weight, float eps,
                           Pack* output, Pack* residual_output,
                           unsigned* tiles) {
  const int t = threadIdx.x, row = blockIdx.x * 1024;
  __shared__ Pack rounded[1024];
  __shared__ float inv, sums[32];
  // Read only local data while the preceding row projection finishes on peers.
  unsigned flag = 0;
  if (t < 8) flag = moore_peer::Arrive(p, rank);
  Pack skip[2], gamma[2], sum[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int off = t + i * 512;
    skip[i] = residual[row + off];
    gamma[i] = weight[off];
  }
  if (t < 8) moore_peer::Wait(p, rank, flag);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int off = t + i * 512;
    Pack a = Sum(p, row + off);
#pragma unroll
    for (int j = 0; j < 8; ++j)
      sum[i].values[j] =
          __float2bfloat16_rn(float(a.values[j]) + float(skip[i].values[j]));
    rounded[off] = sum[i];
    residual_output[row + off] = sum[i];
  }
  // On an ordered stream the next collective's entry barrier also
  // certifies completion of all remote reads from this input.
  __syncthreads();
  if constexpr (!DeferRelease) {
    if (t < 8) flag = moore_peer::Arrive(p, rank);
  }
  // Two logical warps per physical warp preserve the original FP32 sum order.
  float energy[2] = {};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int lane = t + i * 512;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float u = float(rounded[(j * 1024 + lane) / 8].values[lane % 8]);
      energy[i] += u * u;
    }
  }
  using WarpReduce = cub::WarpReduce<float, 32>;
  __shared__ typename WarpReduce::TempStorage storage[16];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    float u = WarpReduce(storage[t / 32]).Sum(energy[i]);
    if (t % 32 == 0) sums[(t + i * 512) / 32] = u;
  }
  __syncthreads();
  if (!t) {
    float norm = sums[0];
#pragma unroll
    for (int j = 1; j < 32; ++j) norm += sums[j];
    inv = rsqrtf(norm / 8192.f + eps);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
      sum[i].values[j] = __float2bfloat16_rn((float(sum[i].values[j]) * inv) *
                                             float(gamma[i].values[j]));
    output[row + t + i * 512] = sum[i];
    if constexpr (Tile) {
      // Also emit the same rounded values in the 16x16 matrix-A layout.
      // Neighbouring lanes own the low and high eight columns of a row.
      using Pair = unsigned __attribute__((ext_vector_type(2)));
      const int r = blockIdx.x, off = t + i * 512;
      auto dst = tiles + (off / 2) * 128 + (r % 8) * 16 + (r / 8) * 2;
      auto p = reinterpret_cast<const unsigned*>(&sum[i]);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        int x = 2 * k, y = x + 1;
        unsigned a = (t & 1) ? p[y] : p[x];
        unsigned b = (t & 1) ? p[x] : p[y];
        unsigned c = __shfl_xor_sync(0xffffffffu, b, 1, 32);
        *reinterpret_cast<Pair*>(dst + 4 * ((t & 1) ? y : x)) =
            (t & 1) ? Pair{c, a} : Pair{a, c};
      }
    }
  }
  if constexpr (!DeferRelease) {
    if (t < 8) moore_peer::Wait(p, rank, flag);
  }
}
}  // namespace
void Launch(const void* input, const void* residual, const void* weight,
            float eps, Group group, size_t rows, void* output,
            void* residual_output, void* stream, void* tiles) {
  if (tiles && (rows != 16 || !group.defer_release ||
                (reinterpret_cast<uintptr_t>(tiles) & 15u)))
    throw std::invalid_argument("Invalid peer RMS gate tiles");
  // All ranks must agree on both the row count and the barrier count.
  const size_t signature = 2 * rows + group.defer_release;
  const auto p = moore_peer::Gather(group.id, group.rank, signature, input,
                                    group.signals.data());
  auto kernel = tiles ? ReduceNorm<true, true>
                      : (group.defer_release ? ReduceNorm<true, false>
                                             : ReduceNorm<false, false>);
  kernel<<<rows, 512, 0, static_cast<musaStream_t>(stream)>>>(
      p, group.rank, static_cast<const Pack*>(residual),
      static_cast<const Pack*>(weight), eps, static_cast<Pack*>(output),
      static_cast<Pack*>(residual_output), static_cast<unsigned*>(tiles));
  if (musaGetLastError() != musaSuccess)
    throw std::runtime_error("Moore peer RMS launch failed");
}
}  // namespace infini::ops::peer_rms
