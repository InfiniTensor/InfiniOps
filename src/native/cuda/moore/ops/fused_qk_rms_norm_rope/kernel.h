#pragma once
#include <cub/block/block_reduce.cuh>

#include "base/fused_qk_rms_norm_rope.h"
#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/runtime_.h"

namespace infini::ops {
namespace moore_qk_rope {
// Preserve the separate 128-thread RMS reduction and BF16 rounding before RoPE.
template <class T>
__global__ void Fused(const int64_t* positions, T* q, T* k, const T* cosine,
                      const T* sine, const T* qw, const T* kw, size_t heads,
                      ptrdiff_t qs, ptrdiff_t ks, ptrdiff_t qh, ptrdiff_t kh,
                      ptrdiff_t cs, ptrdiff_t ss, float eps) {
  using C = Caster<Device::Type::kMoore>;
  using Reduce = cub::BlockReduce<float, 128>;
  __shared__ typename Reduce::TempStorage temp;
  __shared__ float inv, values[128];
  const int t = threadIdx.x;
  const auto token = blockIdx.x;
  const auto head = blockIdx.y;
  const bool query = head < heads;
  auto* row =
      query ? q + token * qs + head * qh : k + token * ks + (head - heads) * kh;
  const auto pos = positions[token];
  const float x = C::Cast<float>(row[t]),
              g = C::Cast<float>((query ? qw : kw)[t]);
  const float c = C::Cast<float>(cosine[pos * cs + (t % 64)]);
  const float s = C::Cast<float>(sine[pos * ss + (t % 64)]);
  const float total = Reduce(temp).Sum(x * x);
  if (t == 0) inv = rsqrtf(total / 128.f + eps);
  __syncthreads();
  const float v = C::Cast<float>(C::Cast<T>(x * g * inv));
  values[t] = v;
  __syncthreads();
  const float other = values[t ^ 64];
  row[t] = C::Cast<T>(t < 64 ? v * c - other * s : v * c + other * s);
}
}  // namespace moore_qk_rope
template <>
class Operator<FusedQkRmsNormRope, Device::Type::kMoore>
    : public FusedQkRmsNormRope {
 public:
  using FusedQkRmsNormRope::FusedQkRmsNormRope;
  bool capture_safe() const override { return true; }
  void operator()(Tensor q, Tensor k, Tensor qw, Tensor kw, float eps,
                  Tensor positions, Tensor cos, Tensor sin) const override {
    if (!q.size(0) || !(q.size(1) + k.size(1))) return;
    auto launch = [&](auto* type) {
      using T = std::remove_pointer_t<decltype(type)>;
      moore_qk_rope::Fused<T><<<dim3(q.size(0), q.size(1) + k.size(1)), 128, 0,
                                static_cast<musaStream_t>(stream_)>>>(
          static_cast<const int64_t*>(positions.data()),
          static_cast<T*>(q.data()), static_cast<T*>(k.data()),
          static_cast<const T*>(cos.data()), static_cast<const T*>(sin.data()),
          static_cast<const T*>(qw.data()), static_cast<const T*>(kw.data()),
          q.size(1), q.stride(0), k.stride(0), q.stride(1), k.stride(1),
          cos.stride(0), sin.stride(0), eps);
    };
    if (q.dtype() == DataType::kBFloat16)
      launch(static_cast<__mt_bfloat16*>(nullptr));
    else
      launch(static_cast<half*>(nullptr));
    const auto status = musaGetLastError();
    if (status != musaSuccess)
      throw std::runtime_error(musaGetErrorString(status));
  }
};
}  // namespace infini::ops
