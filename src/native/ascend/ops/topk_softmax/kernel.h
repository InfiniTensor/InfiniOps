#ifndef INFINI_OPS_ASCEND_TOPK_SOFTMAX_KERNEL_H_
#define INFINI_OPS_ASCEND_TOPK_SOFTMAX_KERNEL_H_

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <optional>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_cast.h"
#include "aclnnop/aclnn_moe_gating_top_k_softmax_v2.h"
#include "base/topk_softmax.h"
#include "native/ascend/common.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

// Ascend `TopkSoftmax`：直接复用 CANN 融合算子
// `aclnnMoeGatingTopKSoftmaxV2`（一次下发完成 topk + softmax）。
//
// 参考实现：`Qwen3 patch/01_Infinicore_moe_ascend_adaptation.patch` 中的
// `src/infiniop/ops/moe_topk_softmax/ascend/moe_topk_softmax_ascend.cc`
// （旧分支 infiniop 版本）。此处按重构后的 `Operator<Key, Device>` 结构重写：
//   * 复用 executor repeatable + `aclSetInputTensorAddr/OutputTensorAddr`
//     刷新地址（与 `argmax` provider 一致），因此可以进入设备图捕获；
//   * gating_output 不是 float32 时先 `aclnnCast` 提升到 float32，
//     因为该 CANN 融合算子要求 x/y 同 dtype 且 Qwen3-MoE 的 logits 是 bf16。
//
// 语义与 vLLM `_moe_C::topk_softmax` 对齐：
//   * renorm = renormalize：对 topk 结果再做一次归一化；
//   * 否则先对整行 softmax，再按 topk 取概率。
// 当前只覆盖 Qwen3-MoE 路径：无 correction bias、无 is_padding、softcap=0，
// 索引输出为 int32（CANN 侧固定 int32）。
template <>
class Operator<TopkSoftmax, Device::Type::kAscend> : public TopkSoftmax {
 public:
  Operator(const Tensor gating_output, std::optional<Tensor> bias,
           std::optional<Tensor> is_padding, const bool renormalize,
           Tensor topk_weights, Tensor topk_indices,
           Tensor token_expert_indices)
      : TopkSoftmax(gating_output, bias, is_padding, renormalize, topk_weights,
                    topk_indices, token_expert_indices),
        gating_cache_(gating_output),
        weights_cache_(topk_weights),
        indices_cache_(topk_indices),
        use_cast_(input_dtype_ != DataType::kFloat32) {
    assert(!bias.has_value() &&
           "Ascend `TopkSoftmax` provider 0 does not support correction bias");
    assert(!is_padding.has_value() &&
           "Ascend `TopkSoftmax` provider 0 does not support `is_padding`");
    assert(softcap_ == 0.0f && min_sum_ == 0.0f &&
           "Ascend `TopkSoftmax` provider 0 does not support softcap/min_sum");
    assert((input_dtype_ == DataType::kFloat32 ||
            input_dtype_ == DataType::kFloat16 ||
            input_dtype_ == DataType::kBFloat16) &&
           "Ascend `TopkSoftmax` supports float32/float16/bfloat16 input");
    assert(index_dtype_ == DataType::kInt32 &&
           "Ascend `TopkSoftmax` requires int32 topk indices");
    assert(topk_weights.dtype() == DataType::kFloat32 &&
           "Ascend `TopkSoftmax` requires float32 topk weights");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;

    gating_cache_.release();
    weights_cache_.release();
    indices_cache_.release();
    ReleaseExecutors();
    if (cast_cache_ != nullptr) {
      cast_cache_->release();
      delete cast_cache_;
      cast_cache_ = nullptr;
    }
    if (cast_data_ != nullptr) {
      aclrtFree(cast_data_);
      cast_data_ = nullptr;
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor gating_output, std::optional<Tensor> bias,
                  std::optional<Tensor> is_padding, const bool renormalize,
                  Tensor topk_weights, Tensor topk_indices,
                  Tensor token_expert_indices) const override {
    ValidateCallMetadata(gating_output, bias, is_padding, renormalize,
                         topk_weights, topk_indices, token_expert_indices);
    (void)token_expert_indices;  // Qwen3-MoE 只消费 weights/indices。
    if (num_tokens_ == 0) {
      return;
    }

    auto stream = static_cast<aclrtStream>(stream_);
    auto t_gating = gating_cache_.get(const_cast<void *>(gating_output.data()));
    auto t_weights = weights_cache_.get(topk_weights.data());
    auto t_indices = indices_cache_.get(topk_indices.data());

    aclTensor *t_input = t_gating;
    void *input_ptr = const_cast<void *>(gating_output.data());

    if (use_cast_) {
      PrepareCast(num_tokens_, num_experts_);
      auto t_cast = cast_cache_->get(cast_data_);
      if (cast_exec_ == nullptr) {
        auto ret = aclnnCastGetWorkspaceSize(t_gating, ACL_FLOAT, t_cast,
                                             &cast_ws_size_, &cast_exec_);
        assert(ret == ACL_SUCCESS &&
               "Ascend `TopkSoftmax` cast workspace query failed");
        aclSetAclOpExecutorRepeatable(cast_exec_);
      } else {
        aclSetInputTensorAddr(cast_exec_, 0, t_gating, input_ptr);
        aclSetOutputTensorAddr(cast_exec_, 0, t_cast, cast_data_);
      }
      t_input = t_cast;
      input_ptr = cast_data_;
    }

    if (topk_exec_ == nullptr) {
      auto ret = aclnnMoeGatingTopKSoftmaxV2GetWorkspaceSize(
          t_input,
          nullptr,  // finishedOptional
          static_cast<int64_t>(topk_),
          static_cast<int64_t>(renormalize ? 1 : 0),
          false,    // outputSoftmaxResultFlag
          t_weights,
          t_indices,
          nullptr,  // softmaxResultOutOptional
          &topk_ws_size_, &topk_exec_);
      assert(ret == ACL_SUCCESS &&
             "Ascend `TopkSoftmax` workspace query failed");
      aclSetAclOpExecutorRepeatable(topk_exec_);
    } else {
      aclSetInputTensorAddr(topk_exec_, 0, t_input, input_ptr);
      aclSetOutputTensorAddr(topk_exec_, 0, t_weights, topk_weights.data());
      aclSetOutputTensorAddr(topk_exec_, 1, t_indices, topk_indices.data());
    }

    const auto workspace_size = std::max(cast_ws_size_, topk_ws_size_);
    auto &arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size);
    if (use_cast_) {
      auto ret = aclnnCast(arena.buf, cast_ws_size_, cast_exec_, stream);
      assert(ret == ACL_SUCCESS && "Ascend `TopkSoftmax` cast failed");
    }
    auto ret = aclnnMoeGatingTopKSoftmaxV2(arena.buf, topk_ws_size_, topk_exec_,
                                           stream);
    assert(ret == ACL_SUCCESS && "Ascend `TopkSoftmax` execution failed");
  }

 private:
  // 训练的 prefill/decode 两种 token 数会让临时张量形状变化，此时重建
  // cast 缓冲与两个 executor。capture 期间形状固定，不会走到这里。
  void PrepareCast(Tensor::Size tokens, Tensor::Size experts) const {
    if (cast_bytes_ == tokens * experts * sizeof(float)) return;

    auto stream = static_cast<aclrtStream>(stream_);
    if (cast_data_ != nullptr) {
      aclrtSynchronizeStream(stream);
      ReleaseExecutors();
      cast_cache_->release();
      delete cast_cache_;
      cast_cache_ = nullptr;
      aclrtFree(cast_data_);
      cast_data_ = nullptr;
    }

    const size_t bytes = static_cast<size_t>(tokens) * experts * sizeof(float);
    auto ret = aclrtMalloc(&cast_data_, bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    assert(ret == ACL_SUCCESS &&
           "Ascend `TopkSoftmax` failed to allocate float32 promotion buffer");
    cast_cache_ = new ascend::AclTensorCache(
        {static_cast<int64_t>(tokens), static_cast<int64_t>(experts)},
        ACL_FLOAT, cast_data_);
    cast_bytes_ = bytes;
  }

  void ReleaseExecutors() const {
    if (cast_exec_ != nullptr) {
      aclDestroyAclOpExecutor(cast_exec_);
      cast_exec_ = nullptr;
    }
    if (topk_exec_ != nullptr) {
      aclDestroyAclOpExecutor(topk_exec_);
      topk_exec_ = nullptr;
    }
  }

  mutable ascend::AclTensorCache gating_cache_;
  mutable ascend::AclTensorCache weights_cache_;
  mutable ascend::AclTensorCache indices_cache_;

  const bool use_cast_;
  mutable void *cast_data_{nullptr};
  mutable size_t cast_bytes_{0};
  mutable ascend::AclTensorCache *cast_cache_{nullptr};
  mutable aclOpExecutor *cast_exec_{nullptr};
  mutable aclOpExecutor *topk_exec_{nullptr};
  mutable uint64_t cast_ws_size_{0};
  mutable uint64_t topk_ws_size_{0};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_TOPK_SOFTMAX_KERNEL_H_
