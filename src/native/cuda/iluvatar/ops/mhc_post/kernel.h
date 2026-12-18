#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdlib>

#include "base/mhc_post.h"
#include "common/mhc.h"

namespace infini::ops {
namespace v4_mhc_post {
// Reuse the four residual vectors and the activation for all four
// destinations. Keep the exact residual-first accumulation and BF16 rounding.
template <int V>
static __global__ void mix_vector(const __nv_bfloat16* activation,
                                  const __nv_bfloat16* residual,
                                  const float* post, const float* matrix,
                                  __nv_bfloat16* out) {
  struct alignas(2 * V) Tile {
    __nv_bfloat16 a[V];
  };
  constexpr int width = 4096 / V;
  const int r = blockIdx.x / (width / 128);
  const int t = (blockIdx.x % (width / 128)) * 128 + threadIdx.x;
  const Tile x = reinterpret_cast<const Tile*>(activation)[r * width + t];
  Tile h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    h[i] = reinterpret_cast<const Tile*>(residual)[(r * 4 + i) * width + t];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    Tile dst;
#pragma unroll
    for (int l = 0; l < V; ++l) {
      float v = matrix[r * 16 + j] * __bfloat162float(h[0].a[l]);
      v = fmaf(post[r * 4 + j], __bfloat162float(x.a[l]), v);
#pragma unroll
      for (int i = 1; i < 4; ++i)
        v = fmaf(matrix[r * 16 + i * 4 + j], __bfloat162float(h[i].a[l]), v);
      dst.a[l] = __float2bfloat16_rn(v);
    }
    reinterpret_cast<Tile*>(out)[(r * 4 + j) * width + t] = dst;
  }
}

static __global__ void mix(const __nv_bfloat16* activation,
                           const __nv_bfloat16* residual, const float* post,
                           const float* matrix, __nv_bfloat16* out, size_t n,
                           size_t hidden) {
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n;
       idx += gridDim.x * blockDim.x) {
    const size_t col = idx % hidden, stream = (idx / hidden) % 4,
                 row = idx / (hidden * 4);
    // Preserve the residual-first FMA order used by the HCU reference.
    float value = matrix[row * 16 + stream] *
                  __bfloat162float(residual[row * 4 * hidden + col]);
    value = fmaf(post[row * 4 + stream],
                 __bfloat162float(activation[row * hidden + col]), value);
    for (unsigned i = 1; i < 4; ++i)
      value =
          fmaf(matrix[row * 16 + i * 4 + stream],
               __bfloat162float(residual[(row * 4 + i) * hidden + col]), value);
    // Match the HCU mHC residual writeback used by SGLang.
    out[idx] = __float2bfloat16_rn(value);
  }
}
}  // namespace v4_mhc_post
template <>
class Operator<MhcPost, Device::Type::kIluvatar> : public MhcPost {
 public:
  using MhcPost::MhcPost;
  bool capture_safe() const override { return true; }
  static bool supports(Tensor x, Tensor r, Tensor p, Tensor m, Tensor y) {
    if (r.ndim() != 3 || r.size(1) != 4 || !r.size(0) || !r.size(2) ||
        r.device().type() != Device::Type::kIluvatar ||
        r.dtype() != DataType::kBFloat16 ||
        x.shape() != Tensor::Shape{r.size(0), r.size(2)} ||
        (p.shape() != Tensor::Shape{r.size(0), 4} &&
         p.shape() != Tensor::Shape{r.size(0), 4, 1}) ||
        m.shape() != Tensor::Shape{r.size(0), 4, 4} || y.shape() != r.shape() ||
        y.dtype() != r.dtype() || x.dtype() != r.dtype() ||
        p.dtype() != DataType::kFloat32 || m.dtype() != DataType::kFloat32)
      return false;
    for (const auto& t : {x, r, p, m, y})
      if (t.device() != r.device() || !t.IsContiguous()) return false;
    return true;
  }
  void operator()(Tensor x, Tensor r, Tensor p, Tensor m,
                  Tensor y) const override {
    if (!supports(x, r, p, m, y))
      throw std::invalid_argument("Invalid mhc_post tensors");
    mhc_detail::CheckDisjoint(y, {x, r, p, m});
    const auto aligned = [](Tensor t) {
      return reinterpret_cast<uintptr_t>(t.data()) % 4 == 0;
    };
    if (r.size(2) == 4096 && r.size(0) <= 65536 && aligned(x) && aligned(r) &&
        aligned(y)) {
      v4_mhc_post::mix_vector<2>
          <<<r.size(0) * 16, 128, 0, static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const __nv_bfloat16*>(x.data()),
              static_cast<const __nv_bfloat16*>(r.data()),
              static_cast<const float*>(p.data()),
              static_cast<const float*>(m.data()),
              static_cast<__nv_bfloat16*>(y.data()));
    } else {
      v4_mhc_post::mix<<<static_cast<unsigned>(std::min<size_t>(
                             (y.numel() - 1) / 128 + 1, 65535)),
                         128, 0, static_cast<cudaStream_t>(stream_)>>>(
          static_cast<const __nv_bfloat16*>(x.data()),
          static_cast<const __nv_bfloat16*>(r.data()),
          static_cast<const float*>(p.data()),
          static_cast<const float*>(m.data()),
          static_cast<__nv_bfloat16*>(y.data()), y.numel(), r.size(2));
    }
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("mhc_post launch failed");
  }
};
}  // namespace infini::ops
