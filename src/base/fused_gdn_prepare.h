#pragma once

#include <stdexcept>
#include <optional>
#include <vector>
#include "operator.h"

namespace infini::ops {

// vllm-ascend cd01a021ee, ops/triton/qwen4_exp/fused_gdn_prepare.py
class FusedGdnPrepare : public Operator<FusedGdnPrepare> {
 public:
  FusedGdnPrepare(const Tensor mixed_qkvz, const Tensor mixed_ba,
                  const int64_t qkv_width, const int64_t num_v_heads,
                  const int64_t head_v_dim, Tensor mixed_qkv, Tensor z,
                  Tensor b, Tensor a, Tensor core_attn_out) {
    if (mixed_qkvz.ndim() != 2 || mixed_ba.ndim() != 2 ||
        qkv_width <= 0 || qkv_width > INT32_MAX || num_v_heads <= 0 ||
        num_v_heads > INT32_MAX || head_v_dim <= 0 || head_v_dim > INT32_MAX ||
        mixed_qkvz.stride(-1) != 1 || mixed_ba.stride(-1) != 1)
      throw std::invalid_argument("invalid GDN projection");
    const auto n = mixed_qkvz.size(0);
    const auto h = static_cast<size_t>(num_v_heads);
    const auto d = static_cast<size_t>(head_v_dim);
    const auto w = static_cast<size_t>(qkv_width);
    if (mixed_qkvz.size(1) != w + h * d || mixed_ba.shape() != Tensor::Shape{n, 2 * h} ||
        mixed_qkv.shape() != Tensor::Shape{n, w} || b.shape() != Tensor::Shape{n, h} ||
        a.shape() != b.shape() || z.shape() != Tensor::Shape{n, h, d} ||
        core_attn_out.shape() != z.shape() || z.stride(-1) != 1 || z.stride(1) != d ||
        !mixed_qkv.IsContiguous() || !a.IsContiguous() || !b.IsContiguous() ||
        !core_attn_out.IsContiguous())
      throw std::invalid_argument("incompatible GDN projection buffers");
    for (const auto& t : {mixed_qkvz, mixed_ba, mixed_qkv, z, b, a, core_attn_out})
      if (t.dtype() != DataType::kBFloat16 || t.device() != mixed_qkvz.device())
        throw std::invalid_argument("GDN projections require BF16");
  }

  virtual void operator()(const Tensor mixed_qkvz, const Tensor mixed_ba,
                  const int64_t qkv_width, const int64_t num_v_heads,
                  const int64_t head_v_dim, Tensor mixed_qkv, Tensor z,
                  Tensor b, Tensor a, Tensor core_attn_out) const = 0;
};

}  // namespace infini::ops
