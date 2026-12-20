#include <musa_runtime.h>

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/ops/moe_unpermute/kernel.h"

namespace infini::ops {
namespace {
using BF = __mt_bfloat16;
template <int Routes>
__global__ void Reduce(const BF* x, const float* scores, const int* inv,
                       BF* out, int topk, int width) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= width) return;
  float sum = 0;
  for (int k = 0; k < (Routes ? Routes : topk); ++k) {
    int r = blockIdx.y * topk + k, row = inv[r];
    if (row >= 0 && row < gridDim.y * topk)
      sum += scores[r] * __bfloat162float(x[row * width + j]);
  }
  out[blockIdx.y * width + j] = __float2bfloat16_rn(sum);
}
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
    if (unsigned(ids[base + i]) >= gridDim.y * 8) continue;
    const PanelPack v = result[ids[base + i] * 512 + col];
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

}  // namespace
void Operator<MoeUnpermute, Device::Type::kMoore>::operator()(
    Tensor x, std::optional<Tensor> scores, Tensor inv,
    std::optional<Tensor> offsets, Tensor out) const {
  if (!supports(x, scores, inv, offsets, out))
    throw std::invalid_argument("Unsupported Moore MoeUnpermute inputs.");
  const auto stream = static_cast<musaStream_t>(stream_);
  if (inv.size(1) == 8 && x.size(1) == 4096 && out.size(0) > 32 &&
      reinterpret_cast<uintptr_t>(x.data()) % 16 == 0) {
    ReducePanels<<<dim3(4, out.size(0)), 128, 0, stream>>>(
        static_cast<const PanelPack*>(x.data()),
        static_cast<const float*>(scores->data()), static_cast<BF*>(out.data()),
        static_cast<const int*>(inv.data()));
  } else if (inv.size(1) == 8) {
    Reduce<8><<<dim3((x.size(1) + 255) / 256, out.size(0)), 256, 0, stream>>>(
        static_cast<const BF*>(x.data()),
        static_cast<const float*>(scores->data()),
        static_cast<const int*>(inv.data()), static_cast<BF*>(out.data()), 8,
        x.size(1));
  } else
    Reduce<0><<<dim3((x.size(1) + 255) / 256, out.size(0)), 256, 0, stream>>>(
        static_cast<const BF*>(x.data()),
        static_cast<const float*>(scores->data()),
        static_cast<const int*>(inv.data()), static_cast<BF*>(out.data()),
        inv.size(1), x.size(1));
  const auto status = musaGetLastError();
  if (status != musaSuccess)
    throw std::runtime_error(musaGetErrorString(status));
}
}  // namespace infini::ops
