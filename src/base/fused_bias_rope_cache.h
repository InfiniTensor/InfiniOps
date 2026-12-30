#pragma once
#include "operator.h"
#include "tensor.h"
namespace infini::ops {
// Apply packed QKV bias, round to BF16, rotate Q in place and write
// rotated K and biased V to unique flattened slots. Negative slots skip K/V.
// The caller must provide valid position indices into [cos | sin].
class FusedBiasRopeCache : public Operator<FusedBiasRopeCache> {
 public:
  FusedBiasRopeCache(Tensor q, const Tensor k, const Tensor v,
                     const Tensor bias, const Tensor positions,
                     const Tensor table, const Tensor slots, Tensor kc,
                     Tensor vc) {
    auto require = [](bool ok) {
      if (!ok)
        throw std::invalid_argument(
            "Invalid fused QKV bias, RoPE or cache layout");
    };
    for (auto t : {q, k, v, bias, table, kc, vc})
      require(t.device() == q.device() && t.dtype() == DataType::kBFloat16);
    require(q.ndim() == 3 && q.size(1) > 0 && q.size(1) <= 32767 &&
            q.size(2) == 128 && q.size(0) <= INT32_MAX);
    for (auto t : {q, k, v})
      require(t.shape() == q.shape() && t.stride(2) == 1 &&
              t.stride(1) == 128 &&
              t.stride(0) >= static_cast<int64_t>(q.size(1)) * 128);
    require(bias.ndim() == 1 && bias.numel() == 3 * q.size(1) * 128 &&
            bias.IsContiguous());
    require(table.ndim() == 2 && table.size(0) > 0 && table.size(1) == 128 &&
            table.IsContiguous());
    for (auto t : {positions, slots})
      require(t.dtype() == DataType::kInt64 && t.device() == q.device() &&
              t.ndim() == 1 && t.size(0) == q.size(0) && t.IsContiguous());
    require(kc.ndim() == 4 && kc.numel() > 0 && kc.size(2) == q.size(1) &&
            kc.size(3) == 128 && kc.shape() == vc.shape() &&
            kc.strides() == vc.strides());
    // Logical [page, token, head, dim] can be head-major within a page.
    require(kc.IsContiguous() ||
            (kc.size(1) == 256 && kc.stride(3) == 1 &&
             kc.stride(2) == 256 * 128 && kc.stride(1) == 128 &&
             kc.stride(0) == static_cast<int64_t>(kc.size(2)) * 256 * 128));
  }
  virtual void operator()(Tensor q, const Tensor k, const Tensor v,
                          const Tensor bias, const Tensor positions,
                          const Tensor table, const Tensor slots, Tensor kc,
                          Tensor vc) const = 0;
};
}  // namespace infini::ops
