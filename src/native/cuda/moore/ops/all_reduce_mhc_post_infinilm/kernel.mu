#include "native/cuda/moore/collective_peer.cuh"

namespace infini::ops::moore_reduce_post {
namespace {
using namespace moore_peer;
using Bf16 = __mt_bfloat16;
template <int Width>
struct alignas(Width * 2) PostSlice {
  Bf16 v[Width];
};

// A CTA owns identical columns on all peers. Preserve the rank order,
// round the reduction to BF16, then evaluate all four residual channels.
template <int Width>
__global__ void ReducePost(Pointers p, const Bf16* residual, const float* post,
                           const float* comb, Bf16* out, int rank) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int token = t / (4096 / Width), h = t % (4096 / Width);
  using S = PostSlice<Width>;
  const float* coef = comb + token * 16;
  const float* add = post + token * 4;
  S rows[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    rows[i] = reinterpret_cast<const S*>(
        residual)[(token * 4 + i) * (4096 / Width) + h];
  Barrier<true>(p, rank);
  float values[Width] = {};
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    S v = reinterpret_cast<const S*>(p.input[g])[t];
#pragma unroll
    for (int l = 0; l < Width; ++l) values[l] += float(v.v[l]);
  }
  Barrier<false>(p, rank);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    S y;
#pragma unroll
    for (int l = 0; l < Width; ++l) {
      float z = add[j] * __bfloat162float(__float2bfloat16_rn(values[l]));
#pragma unroll
      for (int i = 0; i < 4; ++i)
        z += coef[i * 4 + j] * __bfloat162float(rows[i].v[l]);
      y.v[l] = __float2bfloat16_rn(z);
    }
    reinterpret_cast<S*>(out)[(token * 4 + j) * (4096 / Width) + h] = y;
  }
}

}  // namespace

void Launch(const void* input, const void* residual, const void* post,
            const void* comb, void* signals, int64_t group_id, int rank,
            void* output, size_t rows, void* user_stream) {
  const auto stream = static_cast<musaStream_t>(user_stream);
  const auto* skip = static_cast<const Bf16*>(residual);
  auto* dest = static_cast<Bf16*>(output);
  const auto* add = static_cast<const float*>(post);
  const auto* mix = static_cast<const float*>(comb);
  if ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(skip) |
       reinterpret_cast<uintptr_t>(dest)) &
      (rows == 32 ? 15 : 7))
    throw std::invalid_argument("Unaligned peer reduction storage");
  const auto p = Gather(group_id, rank, rows, input, signals);
  if (rows == 4)
    ReducePost<2><<<32, 256, 0, stream>>>(p, skip, add, mix, dest, rank);
  else if (rows == 32)
    ReducePost<8><<<32, 512, 0, stream>>>(p, skip, add, mix, dest, rank);
  else
    ReducePost<4><<<32, rows == 8 ? 256 : 512, 0, stream>>>(p, skip, add, mix,
                                                            dest, rank);
  if (musaGetLastError() != musaSuccess)
    throw std::runtime_error("AllReduceMhcPost launch failed");
}
}  // namespace infini::ops::moore_reduce_post
