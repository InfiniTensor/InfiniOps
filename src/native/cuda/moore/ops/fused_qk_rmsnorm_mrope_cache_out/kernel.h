#pragma once
#include <cmath>

#include "base/fused_qk_rmsnorm_mrope_cache_out.h"
#include "native/cuda/moore/ops/fused_qk_rms_norm_rope/kernel.h"

namespace infini::ops {
template <>
class Operator<FusedQkRmsnormMropeCacheOut, Device::Type::kMoore>
    : public FusedQkRmsnormMropeCacheOut {
 public:
  using FusedQkRmsnormMropeCacheOut::FusedQkRmsnormMropeCacheOut;
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor q, const Tensor k, const Tensor v,
                       const Tensor q_weight, const Tensor k_weight,
                       const Tensor positions, const Tensor cos_sin_cache,
                       const Tensor slot_mapping, bool is_neox,
                       int64_t mrope_section_t, int64_t mrope_section_h,
                       int64_t mrope_section_w, bool is_interleaved, float eps,
                       bool gemma, Tensor q_out, Tensor k_out, Tensor key_cache,
                       Tensor value_cache) {
    if (!is_neox || is_interleaved || gemma || mrope_section_t != 64 ||
        mrope_section_h != 0 || mrope_section_w != 0 || !std::isfinite(eps) ||
        eps <= 0 || q.ndim() != 3 || !q.size(0) || q.size(0) > UINT32_MAX ||
        !q.size(1) || q.size(1) > 65534 || q.size(2) != 128 ||
        q.device().type() != Device::Type::kMoore)
      return false;
    const size_t tokens = q.size(0);
    const auto valid = [&](Tensor t, DataType dtype) {
      return t.device() == q.device() && t.dtype() == dtype && t.data();
    };
    for (auto t : {q, k, v, q_weight, k_weight, cos_sin_cache, q_out, k_out,
                   key_cache, value_cache})
      if (!valid(t, DataType::kBFloat16)) return false;
    if (k.shape() != Tensor::Shape{tokens, 1, 128} || v.shape() != k.shape() ||
        q_out.shape() != q.shape() || k_out.shape() != k.shape())
      return false;
    for (auto t : {q, k, v, q_out, k_out})
      if (t.stride(2) != 1 || t.stride(1) < 128 ||
          t.stride(0) < static_cast<int64_t>(t.size(1) - 1) * t.stride(1) + 128)
        return false;
    for (auto t : {q_weight, k_weight})
      if (t.shape() != Tensor::Shape{128} || !t.IsContiguous()) return false;
    if (cos_sin_cache.ndim() != 2 || !cos_sin_cache.size(0) ||
        cos_sin_cache.size(1) != 128 || !cos_sin_cache.IsContiguous() ||
        !valid(positions, DataType::kInt64) ||
        positions.shape() != Tensor::Shape{3, tokens} ||
        positions.stride(1) != 1 || !valid(slot_mapping, DataType::kInt64) ||
        slot_mapping.shape() != Tensor::Shape{tokens} ||
        !slot_mapping.IsContiguous())
      return false;
    return key_cache.ndim() == 2 && key_cache.size(0) &&
           key_cache.size(1) == 128 &&
           key_cache.shape() == value_cache.shape() &&
           key_cache.IsContiguous() && value_cache.IsContiguous() &&
           key_cache.data() != value_cache.data() &&
           q_out.data() != k_out.data();
  }

  void operator()(Tensor q, Tensor k, const Tensor v, const Tensor q_weight,
                  const Tensor k_weight, const Tensor positions,
                  const Tensor cos_sin_cache, const Tensor slot_mapping,
                  bool is_neox, int64_t mrope_section_t,
                  int64_t mrope_section_h, int64_t mrope_section_w,
                  bool is_interleaved, float eps, bool gemma, Tensor q_out,
                  Tensor k_out, Tensor key_cache,
                  Tensor value_cache) const override {
    using T = __mt_bfloat16;
    moore_qk_rope::CacheView<T> cache{
        static_cast<const int64_t*>(slot_mapping.data()),
        static_cast<const T*>(v.data()),
        static_cast<T*>(key_cache.data()),
        static_cast<T*>(value_cache.data()),
        v.stride(0),
        key_cache.size(0),
        static_cast<T*>(q_out.data()),
        static_cast<T*>(k_out.data()),
        q_out.stride(0),
        k_out.stride(0),
        q_out.stride(1),
        k_out.stride(1)};
    const auto* table = static_cast<const T*>(cos_sin_cache.data());
    // Sections (64, 0, 0) select only the first row of positions.
    moore_qk_rope::Fused<T, true><<<dim3(q.size(0), q.size(1) + 1), 128, 0,
                                    static_cast<musaStream_t>(stream_)>>>(
        static_cast<const int64_t*>(positions.data()),
        static_cast<T*>(q.data()), static_cast<T*>(k.data()), table, table + 64,
        static_cast<const T*>(q_weight.data()),
        static_cast<const T*>(k_weight.data()), q.size(1), q.stride(0),
        k.stride(0), q.stride(1), k.stride(1), 128, 128, eps, cache);
    const auto status = musaGetLastError();
    if (status != musaSuccess)
      throw std::runtime_error(musaGetErrorString(status));
  }
};
}  // namespace infini::ops
