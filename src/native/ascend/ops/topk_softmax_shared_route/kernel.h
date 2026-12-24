#ifndef INFINI_OPS_ASCEND_TOPK_SOFTMAX_SHARED_ROUTE_KERNEL_H_
#define INFINI_OPS_ASCEND_TOPK_SOFTMAX_SHARED_ROUTE_KERNEL_H_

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
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "base/topk_softmax_shared_route.h"
#include "native/ascend/common.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<TopkSoftmaxSharedRoute, Device::Type::kAscend>
    : public TopkSoftmaxSharedRoute {
 public:
  Operator(const Tensor gating_output, std::optional<Tensor> bias,
           std::optional<Tensor> is_padding, const Tensor shared_logits,
           bool renormalize, int64_t shared_expert, Tensor topk_weights,
           Tensor topk_indices, Tensor token_expert_indices)
      : TopkSoftmaxSharedRoute(gating_output, bias, is_padding, shared_logits,
                               renormalize, shared_expert, topk_weights,
                               topk_indices, token_expert_indices),
        device_route_(!bias && !is_padding && gating_output.size(0) > 0 &&
                       topk_indices.dtype() == DataType::kInt32 &&
                       gating_output.size(1) == 256 && topk_weights.size(1) == 9 &&
                       gating_output.IsContiguous() &&
                       topk_weights.IsContiguous() && topk_indices.IsContiguous() &&
                       token_expert_indices.IsContiguous()) {}

  bool capture_safe() const override { return device_route_; }

 private:
  bool device_route_;

 public:

  void operator()(const Tensor gating_output, std::optional<Tensor> bias,
                  std::optional<Tensor> is_padding, const Tensor shared_logits,
                  bool renormalize, int64_t shared_expert, Tensor topk_weights,
                  Tensor topk_indices,
                  Tensor token_expert_indices) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const size_t tokens = gating_output.size(0);
    const size_t num_experts = gating_output.size(1);
    const size_t out_k = topk_weights.size(1);
    const size_t topk = out_k - 1;
    const DataType dt = gating_output.dtype();
    const size_t elem = ascend::qwen4::ElemBytes(dt);
    if (device_route_) {
      using namespace ascend::qwen4;
      constexpr int64_t k = 8;
      constexpr int64_t experts = 256;
      const int64_t n = static_cast<int64_t>(tokens);
      const size_t bytes = n * experts * sizeof(float);
      const size_t col = Align256(n * sizeof(float));
      auto* scratch = static_cast<uint8_t*>(ascend::GetWorkspacePool().Ensure(
          stream, 2 * bytes + (3 + 2 * k) * col, "shared_route").buf);
      AclTensorGuard gate(ascend::BuildAclTensor(gating_output));
      AclTensorGuard shared(ascend::BuildAclTensor(shared_logits));
      auto gate32 = MakeContigTensor({n, experts}, ACL_FLOAT, scratch);
      auto aux = MakeContigTensor({n, experts}, ACL_FLOAT, scratch + bytes);
      auto shared32 = MakeContigTensor({n, 1}, ACL_FLOAT, scratch + 2 * bytes);
      const aclTensor* x = gate;
      const aclTensor* z = shared;
      if (dt != DataType::kFloat32) {
        RunCast(gate, ACL_FLOAT, gate32, stream);
        RunCast(shared, ACL_FLOAT, shared32, stream);
        x = gate32;
        z = shared32;
      }
      auto* weights = static_cast<float*>(topk_weights.data());
      auto* ids = static_cast<int32_t*>(topk_indices.data());
      auto w = MakeContigTensor({n, k}, ACL_FLOAT, n == 1 ? static_cast<void*>(weights) : scratch + 2 * bytes + 3 * col);
      auto idx = MakeContigTensor({n, k}, ACL_INT32, n == 1 ? static_cast<void*>(ids) : scratch + 2 * bytes + 3 * col + k * col);
      ascend::elementwise::Run(
          stream, "aclnnMoeGatingTopK", aclnnMoeGatingTopKGetWorkspaceSize,
          aclnnMoeGatingTopK, x, nullptr, k, 1, 1, 1,
          static_cast<int64_t>(renormalize), 0, false, 1.0, 1e-20, w, idx, aux);
      auto sw = MakeContigTensor({n, 1}, ACL_FLOAT, n == 1 ? static_cast<void*>(weights + k) : scratch + 2 * bytes + col);
      auto sid = MakeContigTensor({n, 1}, ACL_INT32, n == 1 ? static_cast<void*>(ids + k) : scratch + 2 * bytes + 2 * col);
      RunSigmoid(z, sw, stream);
      RunFillScalarI32(sid, static_cast<int32_t>(shared_expert), stream);
      if (n > 1) {
        auto w_out = MakeStridedTensor({n, k}, {k + 1, 1}, ACL_FLOAT, weights);
        auto i_out = MakeStridedTensor({n, k}, {k + 1, 1}, ACL_INT32, ids);
        auto sw_out = MakeStridedTensor({n, 1}, {k + 1, 1}, ACL_FLOAT, weights, k);
        auto si_out = MakeStridedTensor({n, 1}, {k + 1, 1}, ACL_INT32, ids, k);
        RunCopy(w_out, w, stream);
        RunCopy(i_out, idx, stream);
        RunCopy(sw_out, sw, stream);
        RunCopy(si_out, sid, stream);
      }
      int64_t start = 0, stop = n * (k + 1), step = 1;
      AclScalarGuard first(aclCreateScalar(&start, ACL_INT64));
      AclScalarGuard last(aclCreateScalar(&stop, ACL_INT64));
      AclScalarGuard delta(aclCreateScalar(&step, ACL_INT64));
      auto flat = MakeContigTensor({stop}, ACL_INT32, n == 1 ? token_expert_indices.data() : scratch);
      ascend::elementwise::Run(stream, "aclnnArange", aclnnArangeGetWorkspaceSize,
                               aclnnArange, first, last, delta, flat);
      if (n > 1) {
        auto src = MakeStridedTensor({n, k + 1}, {1, n}, ACL_INT32, scratch);
        auto dst = MakeContigTensor({n, k + 1}, ACL_INT32, token_expert_indices.data());
        RunCopy(dst, src, stream);
      }
      return;
    }
    const size_t s_stride = static_cast<size_t>(shared_logits.stride(0));
    const size_t s_elems = tokens > 0 ? (tokens - 1) * s_stride + 1 : 0;

    auto gate_h = ascend::qwen4::CopyD2HBytes(
        gating_output.data(), gating_output.numel() * elem, stream);
    auto sh_h =
        ascend::qwen4::CopyD2HBytes(shared_logits.data(), s_elems * elem, stream);
    std::vector<uint8_t> bias_h;
    DataType bias_dt = DataType::kFloat32;
    if (bias.has_value()) {
      bias_dt = bias->dtype();
      bias_h = ascend::qwen4::CopyD2HBytes(
          bias->data(), bias->numel() * ascend::qwen4::ElemBytes(bias_dt), stream);
    }
    std::vector<uint8_t> pad_h;
    if (is_padding.has_value()) {
      pad_h = ascend::qwen4::CopyD2HBytes(is_padding->data(), tokens, stream);
    }

    std::vector<float> out_w(tokens * out_k, 0.0f);
    std::vector<int32_t> out_i32(tokens * out_k, 0);
    std::vector<int32_t> out_tei(tokens * out_k, 0);
    std::vector<float> probs(num_experts);
    std::vector<size_t> order(num_experts);

    for (size_t t = 0; t < tokens; ++t) {
      bool padded = !pad_h.empty() && pad_h[t] != 0;
      // Mask routed expert IDs only. Preserve probabilities and the shared lane.
      float max_v = -1e30f;
      for (size_t e = 0; e < num_experts; ++e) {
        float v = ascend::qwen4::LoadScalar(gate_h.data(), t * num_experts + e, dt);
        probs[e] = v;
        if (v > max_v) max_v = v;
      }
      float sum = 0.0f;
      for (size_t e = 0; e < num_experts; ++e) {
        probs[e] = std::exp(probs[e] - max_v);
        sum += probs[e];
      }
      float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
      for (size_t e = 0; e < num_experts; ++e) probs[e] *= inv_sum;

      std::iota(order.begin(), order.end(), 0);
      auto score = [&](size_t e) {
        float s = probs[e];
        if (bias.has_value()) {
          s += ascend::qwen4::LoadScalar(bias_h.data(), e, bias_dt);
        }
        return s;
      };
      std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                        [&](size_t a, size_t b) {
                          float sa = score(a), sb = score(b);
                          return sa != sb ? sa > sb : a < b;
                        });
      float topk_sum = 0.0f;
      for (size_t k = 0; k < topk; ++k) {
        out_w[t * out_k + k] = probs[order[k]];
        out_i32[t * out_k + k] = padded ? -1 : static_cast<int32_t>(order[k]);
        out_tei[t * out_k + k] = static_cast<int32_t>(k * tokens + t);
        topk_sum += out_w[t * out_k + k];
      }
      if (renormalize && topk_sum > 0.0f) {
        for (size_t k = 0; k < topk; ++k) out_w[t * out_k + k] /= topk_sum;
      }
      float sl = ascend::qwen4::LoadScalar(sh_h.data(), t * s_stride, dt);
      out_w[t * out_k + topk] = 1.0f / (1.0f + std::exp(-sl));
      out_i32[t * out_k + topk] = static_cast<int32_t>(shared_expert);
      out_tei[t * out_k + topk] = static_cast<int32_t>(topk * tokens + t);
    }

    ascend::qwen4::CopyH2DBytes(topk_weights.data(), out_w.data(),
                                out_w.size() * sizeof(float), stream);
    if (topk_indices.dtype() == DataType::kInt32) {
      ascend::qwen4::CopyH2DBytes(topk_indices.data(), out_i32.data(),
                                  out_i32.size() * sizeof(int32_t), stream);
    } else {
      std::vector<int64_t> out_i64(out_i32.begin(), out_i32.end());
      ascend::qwen4::CopyH2DBytes(topk_indices.data(), out_i64.data(),
                                  out_i64.size() * sizeof(int64_t), stream);
    }
    ascend::qwen4::CopyH2DBytes(token_expert_indices.data(), out_tei.data(),
                                out_tei.size() * sizeof(int32_t), stream);
  }
};

}  // namespace infini::ops

#endif
