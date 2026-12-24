#pragma once

#include <stdexcept>
#include <optional>
#include <vector>
#include "operator.h"

namespace infini::ops {

// vllm-ascend cd01a021ee, ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py
class TritonSplitQkvRmsnormMrope : public Operator<TritonSplitQkvRmsnormMrope> {
 public:
  TritonSplitQkvRmsnormMrope(const Tensor qkv, const Tensor q_weight, const Tensor k_weight,
                  const Tensor cos_sin, const int64_t num_q_heads, const int64_t num_kv_heads,
                  const int64_t head_size, const double eps, const std::vector<int64_t> mrope_section,
                  const bool is_interleaved, const std::optional<int64_t> rope_dim,
                  const std::optional<Tensor> q_bias, const std::optional<Tensor> k_bias,
                  const bool has_gate, const std::optional<Tensor> positions,
                  const double weight_offset, Tensor q, Tensor k, Tensor v, Tensor gate) {
    auto dim = rope_dim.value_or(head_size);
    if (qkv.ndim() != 2 || num_q_heads <= 0 || num_q_heads > INT32_MAX ||
        num_kv_heads <= 0 || num_kv_heads > INT32_MAX || eps <= 0 ||
        (head_size != 256 && head_size != 128) || dim <= 0 || dim > head_size || dim % 2 ||
        mrope_section.size() != 3 || q_bias || k_bias)
      throw std::invalid_argument("invalid QKV MRoPE parameters or unsupported bias");
    for (const auto& t : {qkv, q_weight, k_weight, cos_sin, q, k, v, gate}) {
      if (!t.IsContiguous() || t.device() != qkv.device() || t.dtype() != DataType::kBFloat16)
        throw std::invalid_argument("QKV MRoPE requires contiguous BF16 tensors");
    }
    auto n = qkv.size(0);
    const size_t qs = num_q_heads * head_size, ks = num_kv_heads * head_size;
    const size_t gs = has_gate ? qs : 0;
    if (qkv.size(1) != qs + gs + 2 * ks || q_weight.shape() != Tensor::Shape{static_cast<size_t>(head_size)} ||
        k_weight.shape() != q_weight.shape() || q.shape() != Tensor::Shape{n, qs} ||
        k.shape() != Tensor::Shape{n, ks} || v.shape() != k.shape() ||
        gate.shape() != Tensor::Shape{n, gs})
      throw std::invalid_argument("invalid QKV projection dimensions");
    if (positions) {
      if (positions->device() != qkv.device() ||
          (positions->dtype() != DataType::kInt32 && positions->dtype() != DataType::kInt64) ||
          (positions->shape() != Tensor::Shape{n} && positions->shape() != Tensor::Shape{3, n}) ||
          cos_sin.ndim() != 2 || !cos_sin.size(0) || cos_sin.size(1) != static_cast<size_t>(dim))
        throw std::invalid_argument("invalid QKV rotary positions");
    } else if (cos_sin.shape() != Tensor::Shape{3, n, static_cast<size_t>(dim)})
      throw std::invalid_argument("invalid QKV rotary cache");
  }

  virtual void operator()(const Tensor qkv, const Tensor q_weight, const Tensor k_weight,
                  const Tensor cos_sin, const int64_t num_q_heads, const int64_t num_kv_heads,
                  const int64_t head_size, const double eps, const std::vector<int64_t> mrope_section,
                  const bool is_interleaved, const std::optional<int64_t> rope_dim,
                  const std::optional<Tensor> q_bias, const std::optional<Tensor> k_bias,
                  const bool has_gate, const std::optional<Tensor> positions,
                  const double weight_offset, Tensor q, Tensor k, Tensor v, Tensor gate) const = 0;
};

}  // namespace infini::ops
