#include <musa_runtime.h>

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/ops/moe_permute/kernel.h"
#include "native/cuda/moore/ops/moe_permute/scan.cuh"

namespace infini::ops {
namespace {
using BF = __mt_bfloat16;
using moore_routing_detail::Scan;
__global__ void Gather(const BF* x, BF* out, const int* inv, int topk,
                       int width) {
  const int r = blockIdx.x, row = inv[r];
  if (row < 0) return;
  if (width % 8 == 0 &&
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) %
           16 ==
       0)) {
    const int packs = width / 8;
    for (int j = threadIdx.x; j < packs; j += blockDim.x)
      reinterpret_cast<int4*>(out)[row * packs + j] =
          reinterpret_cast<const int4*>(x)[r / topk * packs + j];
    return;
  }
  for (int j = threadIdx.x; j < width; j += blockDim.x)
    out[row * width + j] = x[r / topk * width + j];
}
}  // namespace
void Operator<MoePermute, Device::Type::kMoore>::operator()(
    Tensor x, Tensor ids, std::optional<Tensor> map, int64_t first,
    std::optional<Tensor> scores, Tensor out, Tensor offsets, Tensor inv,
    std::optional<Tensor> idx, std::optional<Tensor> weights) const {
  if (!supports(x, ids, map, first, scores, out, offsets, inv, idx, weights))
    throw std::invalid_argument("Unsupported Moore MoePermute inputs.");
  const auto stream = static_cast<musaStream_t>(stream_);
  const int rows = ids.numel();
  if (rows > 256)
    Scan<true><<<1, 256, 0, stream>>>(
        static_cast<const int*>(ids.data()), static_cast<int*>(offsets.data()),
        static_cast<int*>(inv.data()), rows, offsets.numel() - 1);
  else
    Scan<false><<<1, 256, 0, stream>>>(
        static_cast<const int*>(ids.data()), static_cast<int*>(offsets.data()),
        static_cast<int*>(inv.data()), rows, offsets.numel() - 1);
  Gather<<<rows, 256, 0, stream>>>(
      static_cast<const BF*>(x.data()), static_cast<BF*>(out.data()),
      static_cast<const int*>(inv.data()), ids.size(1), x.size(1));
  const auto status = musaGetLastError();
  if (status != musaSuccess)
    throw std::runtime_error(musaGetErrorString(status));
}
}  // namespace infini::ops
