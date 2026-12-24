#ifndef INFINI_OPS_ASCEND_TOPK_SOFTMAX_KERNEL_H_
#define INFINI_OPS_ASCEND_TOPK_SOFTMAX_KERNEL_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnnop/aclnn_arange.h"
#include "aclnnop/aclnn_moe_gating_top_k.h"
#include "native/ascend/elementwise_aclnn_.h"
#include "base/topk_softmax.h"
#include "native/ascend/common.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<TopkSoftmax, Device::Type::kAscend> : public TopkSoftmax {
 public:
  Operator(const Tensor gating_output, std::optional<Tensor> bias,
           std::optional<Tensor> is_padding, const bool renormalize,
           Tensor topk_weights, Tensor topk_indices,
           Tensor token_expert_indices)
      : TopkSoftmax(gating_output, bias, is_padding, renormalize, topk_weights,
                    topk_indices, token_expert_indices),
        can_npu_(!bias.has_value() && !is_padding.has_value() && softcap_ == 0.0f) {}

  bool capture_safe() const override { return can_npu_; }

  void operator()(const Tensor gating_output, std::optional<Tensor> bias,
                  std::optional<Tensor> is_padding, const bool renormalize,
                  Tensor topk_weights, Tensor topk_indices,
                  Tensor token_expert_indices) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t tokens = static_cast<int64_t>(gating_output.size(0));
    const int64_t num_experts = static_cast<int64_t>(gating_output.size(1));
    const int64_t topk = static_cast<int64_t>(topk_weights.size(1));
    if (tokens == 0) return;

    if (!bias.has_value() && !is_padding.has_value() && softcap_ == 0.0f) {
      // The Qwen4 router can perform softmax and renormalization together.
      const bool fused = num_experts == 256 && topk == 8 && min_sum_ == 0.0f;
      const size_t gate_f32_b = ascend::qwen4::Align256(static_cast<size_t>(tokens * num_experts) * sizeof(float));
      const size_t vals_f32_b = ascend::qwen4::Align256(static_cast<size_t>(tokens * topk) * sizeof(float));
      const size_t idx_i32_b = ascend::qwen4::Align256(static_cast<size_t>(tokens * topk) * sizeof(int32_t));
      const size_t sum_f32_b = ascend::qwen4::Align256(static_cast<size_t>(tokens) * sizeof(float));

      auto& tmp = ascend::GetWorkspacePool().Ensure(
          stream, gate_f32_b + vals_f32_b + idx_i32_b + sum_f32_b +
                      (fused ? gate_f32_b : 0), "qwen4_tmp");
      auto* base = static_cast<uint8_t*>(tmp.buf);
      void* gate_f32_p = base;
      void* vals_f32_p = base + gate_f32_b;
      void* idx_i32_p = base + gate_f32_b + vals_f32_b;
      void* sum_f32_p = base + gate_f32_b + vals_f32_b + idx_i32_b;

      ascend::qwen4::AclTensorGuard t_gate_in(ascend::BuildAclTensor(gating_output));
      auto t_gate_f32 = ascend::qwen4::MakeContigTensor({tokens, num_experts}, ACL_FLOAT, gate_f32_p);
      const aclTensor* x_ptr = nullptr;
      if (gating_output.dtype() == DataType::kFloat32 && gating_output.IsContiguous()) {
        x_ptr = t_gate_in;
      } else {
        ascend::qwen4::RunCast(t_gate_in, ACL_FLOAT, t_gate_f32, stream);
        x_ptr = t_gate_f32;
      }

      auto t_out_w = ascend::qwen4::MakeContigTensor({tokens, topk}, ACL_FLOAT, topk_weights.data());
      auto t_vals = renormalize
                        ? ascend::qwen4::MakeContigTensor({tokens, topk}, ACL_FLOAT, vals_f32_p)
                        : ascend::qwen4::MakeContigTensor({tokens, topk}, ACL_FLOAT, topk_weights.data());
      auto t_idx32 = (topk_indices.dtype() == DataType::kInt32)
                         ? ascend::qwen4::MakeContigTensor({tokens, topk}, ACL_INT32, topk_indices.data())
                         : ascend::qwen4::MakeContigTensor({tokens, topk}, ACL_INT32, idx_i32_p);

      // renorm = 0: softmax over all experts, then top-k (matches Qwen4 routing).
      if (fused) {
        auto aux = ascend::qwen4::MakeContigTensor(
            {tokens, num_experts}, ACL_FLOAT,
            static_cast<uint8_t*>(sum_f32_p) + sum_f32_b);
        ascend::elementwise::Run(
            stream, "aclnnMoeGatingTopK", aclnnMoeGatingTopKGetWorkspaceSize,
            aclnnMoeGatingTopK, x_ptr, nullptr, topk, 1, 1, 1,
            static_cast<int64_t>(renormalize), 0, false, 1.0, 1e-20,
            t_out_w, t_idx32, aux);
      } else {
        ascend::qwen4::RunMoeGatingTopKSoftmaxV2(
            x_ptr, topk, 0, t_vals, t_idx32, stream);
      }

      // vLLM token_expert_indices[t, j] = j * tokens + t.
      int64_t start = 0, stop = tokens * topk, step = 1;
      ascend::qwen4::AclScalarGuard first(aclCreateScalar(&start, ACL_INT64));
      ascend::qwen4::AclScalarGuard last(aclCreateScalar(&stop, ACL_INT64));
      ascend::qwen4::AclScalarGuard delta(aclCreateScalar(&step, ACL_INT64));
      auto flat = ascend::qwen4::MakeContigTensor({stop}, ACL_INT32, gate_f32_p);
      ascend::elementwise::Run(stream, "aclnnArange", aclnnArangeGetWorkspaceSize,
                               aclnnArange, first, last, delta, flat);
      auto routes = ascend::qwen4::MakeStridedTensor(
          {tokens, topk}, {1, tokens}, ACL_INT32, gate_f32_p);
      auto dest = ascend::qwen4::MakeContigTensor(
          {tokens, topk}, ACL_INT32, token_expert_indices.data());
      ascend::qwen4::RunCopy(dest, routes, stream);

      if (!fused && renormalize) {
        auto t_sum = ascend::qwen4::MakeContigTensor({tokens, 1}, ACL_FLOAT, sum_f32_p);
        ascend::qwen4::RunReduceSum(t_vals, {1}, true, ACL_FLOAT, t_sum, stream);
        if (min_sum_ > 0.0f) {
          ascend::qwen4::RunAdds(t_sum, min_sum_, 1.0f, t_sum, stream);
        }
        ascend::qwen4::RunDiv(t_vals, t_sum, t_out_w, stream);
      }

      if (topk_indices.dtype() != DataType::kInt32) {
        auto t_out_i = ascend::qwen4::MakeContigTensor(
            {tokens, topk}, ascend::ToAclDtype(topk_indices.dtype()), topk_indices.data());
        ascend::qwen4::RunCast(t_idx32, ascend::ToAclDtype(topk_indices.dtype()), t_out_i, stream);
      }
      return;
    }

    // Fallback path when bias / is_padding / softcap is used.
    const DataType dt = gating_output.dtype();
    const size_t elem = ascend::qwen4::ElemBytes(dt);
    const size_t n_exp = static_cast<size_t>(num_experts);
    const size_t n_tok = static_cast<size_t>(tokens);
    const size_t k_u = static_cast<size_t>(topk);

    auto gate_h = ascend::qwen4::CopyD2HBytes(gating_output.data(), gating_output.numel() * elem, stream);
    std::vector<uint8_t> bias_h;
    DataType bias_dt = dt;
    if (bias.has_value()) {
      bias_dt = bias->dtype();
      bias_h = ascend::qwen4::CopyD2HBytes(bias->data(), bias->numel() * ascend::qwen4::ElemBytes(bias_dt), stream);
    }
    std::vector<int64_t> pad_h;
    if (is_padding.has_value()) pad_h = ascend::qwen4::ReadIndices(*is_padding, stream);

    std::vector<float> out_w(n_tok * k_u, 0.0f);
    std::vector<int32_t> out_i32(n_tok * k_u, 0);
    std::vector<int64_t> out_i64(n_tok * k_u, 0);
    std::vector<float> logits(n_exp), probs(n_exp), scores(n_exp);
    std::vector<size_t> order(n_exp);

    for (size_t t = 0; t < n_tok; ++t) {
      const bool padded = is_padding.has_value() && pad_h[t] != 0;
      float max_v = -1e30f;
      for (size_t e = 0; e < n_exp; ++e) {
        float v = ascend::qwen4::LoadScalar(gate_h.data(), t * n_exp + e, dt);
        if (softcap_ > 0.0f) v = softcap_ * std::tanh(v / softcap_);
        logits[e] = v;
        if (v > max_v) max_v = v;
      }
      float sum_exp = 0.0f;
      for (size_t e = 0; e < n_exp; ++e) {
        probs[e] = std::exp(logits[e] - max_v);
        sum_exp += probs[e];
      }
      const float inv_sum = 1.0f / sum_exp;
      for (size_t e = 0; e < n_exp; ++e) {
        probs[e] *= inv_sum;
        scores[e] = probs[e] + (bias.has_value() ? ascend::qwen4::LoadScalar(bias_h.data(), e, bias_dt) : 0.0f);
      }
      std::iota(order.begin(), order.end(), 0);
      std::partial_sort(order.begin(), order.begin() + k_u, order.end(),
                        [&](size_t a, size_t b) {
                          return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
                        });
      float w_sum = 0.0f;
      for (size_t j = 0; j < k_u; ++j) {
        const size_t e = order[j];
        out_w[t * k_u + j] = padded ? 0.0f : probs[e];
        out_i32[t * k_u + j] = padded ? -1 : static_cast<int32_t>(e);
        out_i64[t * k_u + j] = padded ? -1 : static_cast<int64_t>(e);
        w_sum += out_w[t * k_u + j];
      }
      if (renormalize && !padded) {
        const float denom = (min_sum_ > 0.0f) ? (w_sum + min_sum_) : (w_sum > 0.0f ? w_sum : 1.0f);
        for (size_t j = 0; j < k_u; ++j) out_w[t * k_u + j] /= denom;
      }
    }

    ascend::qwen4::CopyH2DBytes(topk_weights.data(), out_w.data(), out_w.size() * sizeof(float), stream);
    if (topk_indices.dtype() == DataType::kInt64) {
      ascend::qwen4::CopyH2DBytes(topk_indices.data(), out_i64.data(), out_i64.size() * sizeof(int64_t), stream);
    } else {
      ascend::qwen4::CopyH2DBytes(topk_indices.data(), out_i32.data(), out_i32.size() * sizeof(int32_t), stream);
    }
    for (size_t t = 0; t < static_cast<size_t>(tokens); ++t)
      for (size_t j = 0; j < k_u; ++j)
        out_i32[t * k_u + j] = static_cast<int32_t>(j * tokens + t);
    ascend::qwen4::CopyH2DBytes(token_expert_indices.data(), out_i32.data(),
                               out_i32.size() * sizeof(int32_t), stream);
  }

 private:
  bool can_npu_{false};
};

}  // namespace infini::ops

#endif
