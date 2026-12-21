#pragma once
#include "base/fused_qk_rms_norm_rope.h"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops {
namespace {
template <class T>
__global__ void MarsQkRmsRope(T* q, T* k, const T* qw, const T* kw,
                              const int64_t* position, const T* cos,
                              const T* sin, int heads, int64_t qs, int64_t ks,
                              int64_t qh, int64_t kh, int64_t cs, int64_t ss,
                              float eps) {
  using Cast = Caster<Device::Type::kMars>;
  const int lane = threadIdx.x;
  const bool query = blockIdx.y < heads;
  const int h = query ? blockIdx.y : blockIdx.y - heads;
  T* row =
      (query ? q : k) + blockIdx.x * (query ? qs : ks) + h * (query ? qh : kh);
  const T* weight = query ? qw : kw;
  const int64_t pos = position[blockIdx.x];
  const float c = Cast::template Cast<float>(cos[pos * cs + lane]);
  const float s = Cast::template Cast<float>(sin[pos * ss + lane]);
  float a = Cast::template Cast<float>(row[lane]);
  float b = Cast::template Cast<float>(row[lane + 64]);
  float sum = a * a + b * b;
#pragma unroll
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d, 32);
  __shared__ float partial[2];
  if (!(lane & 31)) partial[lane / 32] = sum;
  __syncthreads();
  float inv = rsqrtf((partial[0] + partial[1]) * (1.f / 128.f) + eps);
  // Preserve the intermediate rounding of Mars RMSNorm.
  T u = Cast::template Cast<T>(a * Cast::template Cast<float>(weight[lane]) *
                               inv);
  T v = Cast::template Cast<T>(
      b * Cast::template Cast<float>(weight[lane + 64]) * inv);
  a = Cast::template Cast<float>(u);
  b = Cast::template Cast<float>(v);
  row[lane] = Cast::template Cast<T>(a * c - b * s);
  row[lane + 64] = Cast::template Cast<T>(b * c + a * s);
}
}  // namespace
template <>
class Operator<FusedQkRmsNormRope, Device::Type::kMars> final
    : public FusedQkRmsNormRope {
 public:
  using FusedQkRmsNormRope::FusedQkRmsNormRope;
  bool capture_safe() const override { return true; }
  void operator()(Tensor q, Tensor k, Tensor qw, Tensor kw, float eps,
                  Tensor pos, Tensor cos, Tensor sin) const override {
    if (!q.size(0) || !(q.size(1) + k.size(1))) return;
    auto launch = [&](auto* ptr) {
      using T = std::remove_pointer_t<decltype(ptr)>;
      MarsQkRmsRope<<<dim3(q.size(0), q.size(1) + k.size(1)), 64, 0,
                      static_cast<hcStream_t>(stream_)>>>(
          static_cast<T*>(q.data()), static_cast<T*>(k.data()),
          static_cast<const T*>(qw.data()), static_cast<const T*>(kw.data()),
          static_cast<const int64_t*>(pos.data()),
          static_cast<const T*>(cos.data()), static_cast<const T*>(sin.data()),
          q.size(1), q.stride(0), k.stride(0), q.stride(1), k.stride(1),
          cos.stride(0), sin.stride(0), eps);
    };
    if (q.dtype() == DataType::kBFloat16)
      launch(static_cast<__hpcc_bfloat16*>(nullptr));
    else
      launch(static_cast<__half*>(nullptr));
  }
};
}  // namespace infini::ops
