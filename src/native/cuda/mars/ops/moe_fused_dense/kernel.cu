#include "native/cuda/mars/ops/mars_moe.cuh"
#include "native/cuda/mars/ops/moe_align_block_size/align.cuh"
#include "native/cuda/mars/ops/moe_fused_dense/kernel.h"

namespace infini::ops {
namespace {
__global__ void Activate(const B* gate_up, B* out, int width, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    int j = i + (i / width) * width;
    float g = __bfloat162float(gate_up[j]);
    out[i] = __float2bfloat16(g / (1.f + expf(-g)) *
                              __bfloat162float(gate_up[j + width]));
  }
}
}  // namespace

size_t Operator<MoeFusedDense, Device::Type::kMars>::workspace_size_in_bytes()
    const {
  size_t pairs = metadata_[5].numel(), e = metadata_[2].size(0);
  size_t mid = metadata_[3].size(2), hidden = metadata_[1].size(1);
  return Align(2 * pairs * std::max(hidden, 2 * mid)) + Align(2 * pairs * mid) +
         4 * (pairs + e * 255 + pairs + e + 1);
}

void Operator<MoeFusedDense, Device::Type::kMars>::operator()(
    Tensor output, const Tensor hidden, const Tensor w13, const Tensor w2,
    const Tensor weights, const Tensor ids, const Tensor sorted,
    const Tensor experts, const Tensor total, size_t block_size,
    const std::optional<Tensor> bias1,
    const std::optional<Tensor> bias2) const {
  Invocation(output, hidden, w13, w2, weights, ids, sorted, experts, total,
             block_size, bias1, bias2);
  moe_detail::Require(!bias1 && !bias2 &&
                      hidden.dtype() == DataType::kBFloat16 &&
                      w13.size(0) <= 1023 && ids.size(1) <= w13.size(0) &&
                      hidden.size(1) % 64 == 0 && w2.size(2) % 64 == 0 &&
                      hidden.size(1) <= 65536 && w2.size(2) <= 65536);
  moe_detail::Workspace(
      workspace_, workspace_size_in_bytes_, workspace_size_in_bytes(),
      {output, hidden, w13, w2, weights, ids, sorted, experts, total});
  auto stream = static_cast<hcStream_t>(stream_);
  int e = w13.size(0), d = hidden.size(1), m = w2.size(2);
  int n = ids.size(0), k = ids.size(1), pairs = ids.numel();
  auto* tmp = static_cast<B*>(workspace_);
  auto* act = tmp + Align(2ULL * pairs * std::max(d, 2 * m)) / 2;
  auto* order = reinterpret_cast<int*>(act + Align(2ULL * pairs * m) / 2);
  auto* groups = order + pairs + e * 255;
  auto* count = groups + pairs + e;
  int previous = 0;
  auto project = [&](const void* x, const Tensor& w, int top, bool last) {
    Gemm gemm(pairs / top, w.size(1), w.size(2), e, top);
    int tile = gemm.tile(top);
    bool reuse = size_t(tile) == block_size;
    int capacity = pairs + std::min(e, pairs) * (tile - 1);
    if (!reuse && previous != tile) {
      if (e == 128 && pairs <= (1 << 20)) {
        mars_moe::Align128<<<1, 256, 0, stream>>>(
            static_cast<const int*>(ids.data()), order, groups, count, pairs,
            tile, capacity, (capacity + tile - 1) / tile);
      } else {
        moe_align_block_size_detail::MoeAlignBlockSizeKernel<
            Device::Type::kMars><<<1, 256, e * sizeof(int), stream>>>(
            static_cast<const int*>(ids.data()), nullptr, order, groups, count,
            pairs, e, tile, capacity, (capacity + tile - 1) / tile, 0);
      }
      previous = tile;
    }
    Owner<hctlassExFuseMoeDesc_t, hctlassExFuseMoeDescDestroy> desc;
    checked(hctlassExFuseMoeDescCreate(
        &desc.h, weights.data(), reuse ? sorted.data() : order,
        reuse ? experts.data() : groups, reuse ? total.data() : count,
        reuse ? sorted.numel() : capacity, top, last));
    hctlassExFuseMoeGemmAlgo_t algo = HCTLASS_EX_FUSE_MOE_ALGO_DEFAULT;
    checked(hctlassExFuseMoeGemmBasic(context(), gemm, x, gemm.a, w.data(),
                                      gemm.b, tmp, gemm.c, desc, &algo, nullptr,
                                      0, stream));
  };
  project(hidden.data(), w13, k, false);
  Activate<<<(pairs * m + 255) / 256, 256, 0, stream>>>(tmp, act, m, pairs * m);
  project(act, w2, 1, true);
  Reduce<<<(n * d + 255) / 256, 256, 0, stream>>>(
      tmp, static_cast<B*>(output.data()), d, k, n * d);
}
}  // namespace infini::ops
