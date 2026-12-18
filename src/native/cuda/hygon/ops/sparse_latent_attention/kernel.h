#pragma once
#include "base/sparse_latent_attention.h"
#include "native/cuda/hygon/ops/sparse_latent_attention/kernel.cuh"
#include "native/cuda/hygon/runtime_.h"

namespace infini::ops {
template <>
class Operator<SparseLatentAttention, Device::Type::kHygon>
    : public SparseLatentAttention {
 public:
  using SparseLatentAttention::SparseLatentAttention;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor q, const Tensor kv, const Tensor indices,
                  const Tensor sink, float scale, Tensor out) const override {
    if (!q.size(0)) return;
    if (q.size(2) > 1024 || q.size(0) > INT_MAX / q.size(1) ||
        indices.size(2) > INT_MAX || kv.size(0) > INT_MAX)
      throw std::invalid_argument(
          "Hygon sparse latent attention requires width <= 1024 and int32 row "
          "counts");
    auto run = [&](auto items) {
      sparse_latent::Attend<decltype(items)::value>
          <<<q.size(0) * q.size(1), 256, 0,
             static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const __nv_bfloat16*>(q.data()),
              static_cast<const __nv_bfloat16*>(kv.data()),
              static_cast<const int*>(indices.data()),
              static_cast<const float*>(sink.data()), scale,
              static_cast<__nv_bfloat16*>(out.data()), q.size(1), q.size(2),
              indices.size(2), kv.size(0));
    };
    using sparse_latent::Pack;
    if (q.size(2) <= 512 && q.size(2) % 8 == 0 &&
        indices.size(2) <= sparse_latent::kMaxScores &&
        (reinterpret_cast<uintptr_t>(q.data()) |
         reinterpret_cast<uintptr_t>(kv.data()) |
         reinterpret_cast<uintptr_t>(out.data())) %
                alignof(Pack) ==
            0) {
      sparse_latent::Buffered<sparse_latent::kMaxScores>
          <<<q.size(0) * q.size(1), 256, 0,
             static_cast<cudaStream_t>(stream_)>>>(
              static_cast<const Pack*>(q.data()),
              static_cast<const Pack*>(kv.data()),
              static_cast<const int*>(indices.data()),
              static_cast<const float*>(sink.data()), scale,
              static_cast<Pack*>(out.data()), q.size(1), q.size(2) / 8,
              indices.size(2), kv.size(0));
    } else if (q.size(2) <= 512)
      run(std::integral_constant<int, 2>{});
    else
      run(std::integral_constant<int, 4>{});
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Hygon sparse latent attention launch failed");
  }
};
}  // namespace infini::ops
