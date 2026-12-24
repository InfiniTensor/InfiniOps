#pragma once

#include <algorithm>
#include "base/triton_split_qkv_rmsnorm_mrope.h"
#include "native/ascend/common.h"
#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_triton_split_qkv_rmsnorm_mrope.h"
#endif

namespace infini::ops {

template <>
class Operator<TritonSplitQkvRmsnormMrope, Device::Type::kAscend> : public TritonSplitQkvRmsnormMrope {
 public:
  using TritonSplitQkvRmsnormMrope::TritonSplitQkvRmsnormMrope;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor qkv, const Tensor q_weight, const Tensor k_weight,
                  const Tensor cos_sin, const int64_t num_q_heads, const int64_t num_kv_heads,
                  const int64_t head_size, const double eps, const std::vector<int64_t> mrope_section,
                  const bool is_interleaved, const std::optional<int64_t> rope_dim,
                  const std::optional<Tensor> q_bias, const std::optional<Tensor> k_bias,
                  const bool has_gate, const std::optional<Tensor> positions,
                  const double weight_offset, Tensor q, Tensor k, Tensor v, Tensor gate) const override {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    auto ptr = [](const Tensor& t) { return const_cast<void*>(t.data()); };
    auto stream = static_cast<aclrtStream>(stream_);
    if (!qkv.numel()) return;
    auto status = aclrtlaunch_triton_split_qkv_rmsnorm_mrope(
        std::min<size_t>(48, qkv.size(0)), stream, ptr(qkv), ptr(q_weight),
        ptr(k_weight), ptr(cos_sin), ptr(positions ? *positions : qkv), ptr(q),
        ptr(k), ptr(v), ptr(has_gate ? gate : q), qkv.size(0), num_q_heads,
        num_kv_heads, head_size, rope_dim.value_or(head_size), eps, mrope_section[0],
        mrope_section[1], mrope_section[2], is_interleaved, has_gate,
        positions ? positions->element_size() : 0, positions ? positions->stride(-1) : 0,
        positions && positions->ndim() == 2 ? positions->stride(0) : 0,
        cos_sin.size(0), positions && weight_offset == 0.0 ? 1.0 : weight_offset);
    if (status != ACL_SUCCESS) throw std::runtime_error("triton_split_qkv_rmsnorm_mrope launch failed");
#else
    throw std::runtime_error("triton_split_qkv_rmsnorm_mrope requires AscendC kernels");
#endif
  }
};

}  // namespace infini::ops
