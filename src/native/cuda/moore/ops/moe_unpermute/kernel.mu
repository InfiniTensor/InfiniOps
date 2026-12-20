#include <musa_runtime.h>

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/ops/moe_unpermute/kernel.h"

namespace infini::ops {
namespace {
using BF = __mt_bfloat16;
__global__ void Reduce(const BF* x, const float* scores, const int* inv,
                       BF* out, int topk, int width) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= width) return;
  float sum = 0;
  for (int k = 0; k < topk; ++k) {
    int r = blockIdx.y * topk + k, row = inv[r];
    if (row >= 0 && row < gridDim.y * topk)
      sum += scores[r] * __bfloat162float(x[row * width + j]);
  }
  out[blockIdx.y * width + j] = __float2bfloat16_rn(sum);
}
}  // namespace
void Operator<MoeUnpermute, Device::Type::kMoore>::operator()(
    Tensor x, std::optional<Tensor> scores, Tensor inv,
    std::optional<Tensor> offsets, Tensor out) const {
  if (!supports(x, scores, inv, offsets, out))
    throw std::invalid_argument("Unsupported Moore MoeUnpermute inputs.");
  const auto stream = static_cast<musaStream_t>(stream_);
  Reduce<<<dim3((x.size(1) + 255) / 256, out.size(0)), 256, 0, stream>>>(
      static_cast<const BF*>(x.data()),
      static_cast<const float*>(scores->data()),
      static_cast<const int*>(inv.data()), static_cast<BF*>(out.data()),
      inv.size(1), x.size(1));
  const auto status = musaGetLastError();
  if (status != musaSuccess)
    throw std::runtime_error(musaGetErrorString(status));
}
}  // namespace infini::ops
