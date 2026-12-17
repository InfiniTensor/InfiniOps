#ifndef INFINI_OPS_ASCEND_SPARSE_ATTN_SHAREDKV_KERNEL_H_
#define INFINI_OPS_ASCEND_SPARSE_ATTN_SHAREDKV_KERNEL_H_

#include <stdexcept>
#include <string>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_sparse_attn_sharedkv.h"
#include "base/sparse_attn_sharedkv.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/optional_tensor_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<SparseAttnSharedkv, Device::Type::kAscend, 0>
    : public SparseAttnSharedkv {
 public:
  static bool supports(const Tensor q, const std::optional<Tensor> ori_kv,
                       const std::optional<Tensor> cmp_kv,
                       const std::optional<Tensor> ori_sparse_indices,
                       const std::optional<Tensor> cmp_sparse_indices,
                       const std::optional<Tensor> ori_block_table,
                       const std::optional<Tensor> cmp_block_table,
                       const std::optional<Tensor> cu_seqlens_q,
                       const std::optional<Tensor> cu_seqlens_ori_kv,
                       const std::optional<Tensor> cu_seqlens_cmp_kv,
                       const std::optional<Tensor> seqused_q,
                       const std::optional<Tensor> seqused_kv,
                       const std::optional<Tensor> sinks,
                       const std::optional<Tensor> metadata, double, int64_t,
                       int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                       std::string layout_q, std::string layout_kv,
                       bool return_softmax_lse, Tensor output,
                       std::optional<Tensor> softmax_lse) {
    for (const auto* t :
         {&ori_kv, &cmp_kv, &ori_sparse_indices, &cmp_sparse_indices,
          &ori_block_table, &cmp_block_table, &cu_seqlens_q, &cu_seqlens_ori_kv,
          &cu_seqlens_cmp_kv, &seqused_q, &seqused_kv, &sinks, &metadata}) {
      if (*t && (*t)->device() != q.device()) return false;
    }
    return output.device().type() == Device::Type::kAscend &&
           q.device() == output.device() && output.IsContiguous() &&
           q.IsContiguous() && output.dtype() == q.dtype() &&
           output.shape() == q.shape() &&
           (!metadata || metadata->dtype() == DataType::kInt32) &&
           (!return_softmax_lse || (softmax_lse && softmax_lse->numel())) &&
           (!softmax_lse || (softmax_lse->device() == q.device() &&
                             softmax_lse->IsContiguous())) &&
           layout_q == "TND" && layout_kv == "PA_ND";
  }

  Operator(const Tensor q, const std::optional<Tensor> ori_kv,
           const std::optional<Tensor> cmp_kv,
           const std::optional<Tensor> ori_sparse_indices,
           const std::optional<Tensor> cmp_sparse_indices,
           const std::optional<Tensor> ori_block_table,
           const std::optional<Tensor> cmp_block_table,
           const std::optional<Tensor> cu_seqlens_q,
           const std::optional<Tensor> cu_seqlens_ori_kv,
           const std::optional<Tensor> cu_seqlens_cmp_kv,
           const std::optional<Tensor> seqused_q,
           const std::optional<Tensor> seqused_kv,
           const std::optional<Tensor> sinks,
           const std::optional<Tensor> metadata, double softmax_scale,
           int64_t cmp_ratio, int64_t ori_mask_mode, int64_t cmp_mask_mode,
           int64_t ori_kv_stride, int64_t cmp_kv_stride, int64_t ori_win_left,
           int64_t ori_win_right, std::string layout_q, std::string layout_kv,
           bool return_softmax_lse, Tensor output,
           std::optional<Tensor> softmax_lse)
      : SparseAttnSharedkv(
            q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
            ori_block_table, cmp_block_table, cu_seqlens_q, cu_seqlens_ori_kv,
            cu_seqlens_cmp_kv, seqused_q, seqused_kv, sinks, metadata,
            softmax_scale, cmp_ratio, ori_mask_mode, cmp_mask_mode,
            ori_kv_stride, cmp_kv_stride, ori_win_left, ori_win_right, layout_q,
            layout_kv, return_softmax_lse, output, softmax_lse),
        output_cache_(output),
        lse_cache_(softmax_lse && softmax_lse->numel()
                       ? ascend::AclTensorCache(*softmax_lse)
                       : ascend::AclTensorCache({0}, ACL_FLOAT, nullptr)),
        q_cache_(q),
        ori_kv_cache_(ori_kv),
        cmp_kv_cache_(cmp_kv),
        ori_sparse_cache_(ori_sparse_indices),
        cmp_sparse_cache_(cmp_sparse_indices),
        ori_block_cache_(ori_block_table),
        cmp_block_cache_(cmp_block_table),
        qlens_cache_(cu_seqlens_q),
        ori_lens_cache_(cu_seqlens_ori_kv),
        cmp_lens_cache_(cu_seqlens_cmp_kv),
        seqused_q_cache_(seqused_q),
        seqused_kv_cache_(seqused_kv),
        sinks_cache_(sinks),
        metadata_cache_(metadata),
        t_output_(output_cache_.get(output.data())),
        t_lse_(lse_cache_.get(softmax_lse ? softmax_lse->data() : nullptr)),
        t_q_(q_cache_.get(const_cast<void*>(q.data()))),
        softmax_scale_(softmax_scale),
        cmp_ratio_(cmp_ratio),
        ori_mask_mode_(ori_mask_mode),
        cmp_mask_mode_(cmp_mask_mode),
        ori_kv_stride_(ori_kv_stride),
        cmp_kv_stride_(cmp_kv_stride),
        ori_win_left_(ori_win_left),
        ori_win_right_(ori_win_right),
        layout_q_(std::move(layout_q)),
        layout_kv_(std::move(layout_kv)),
        return_softmax_lse_(return_softmax_lse) {
    if (!supports(q, ori_kv, cmp_kv, ori_sparse_indices, cmp_sparse_indices,
                  ori_block_table, cmp_block_table, cu_seqlens_q,
                  cu_seqlens_ori_kv, cu_seqlens_cmp_kv, seqused_q, seqused_kv,
                  sinks, metadata, softmax_scale_, cmp_ratio_, ori_mask_mode_,
                  cmp_mask_mode_, ori_kv_stride_, cmp_kv_stride_, ori_win_left_,
                  ori_win_right_, layout_q_, layout_kv_, return_softmax_lse_,
                  output, softmax_lse)) {
      throw std::invalid_argument(
          "unsupported Ascend SparseAttnSharedkv operands");
    }
    ascend::CheckAcl(
        aclnnSparseAttnSharedkvGetWorkspaceSize(
            t_q_, ori_kv_cache_.get(), cmp_kv_cache_.get(),
            ori_sparse_cache_.get(), cmp_sparse_cache_.get(),
            ori_block_cache_.get(), cmp_block_cache_.get(), qlens_cache_.get(),
            ori_lens_cache_.get(), cmp_lens_cache_.get(),
            seqused_q_cache_.get(), seqused_kv_cache_.get(), sinks_cache_.get(),
            metadata_cache_.get(), softmax_scale_, cmp_ratio_, ori_mask_mode_,
            cmp_mask_mode_, ori_kv_stride_, cmp_kv_stride_, ori_win_left_,
            ori_win_right_, const_cast<char*>(layout_q_.c_str()),
            const_cast<char*>(layout_kv_.c_str()), return_softmax_lse_,
            t_output_, t_lse_, &workspace_size_, &executor_),
        "SparseAttnSharedkv workspace query");
    ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                     "SparseAttnSharedkv repeatable executor");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;
    output_cache_.release();
    lse_cache_.release();
    q_cache_.release();
    ori_kv_cache_.release();
    cmp_kv_cache_.release();
    ori_sparse_cache_.release();
    cmp_sparse_cache_.release();
    ori_block_cache_.release();
    cmp_block_cache_.release();
    qlens_cache_.release();
    ori_lens_cache_.release();
    cmp_lens_cache_.release();
    seqused_q_cache_.release();
    seqused_kv_cache_.release();
    sinks_cache_.release();
    metadata_cache_.release();
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor q, const std::optional<Tensor> ori_kv,
                  const std::optional<Tensor> cmp_kv,
                  const std::optional<Tensor> ori_sparse_indices,
                  const std::optional<Tensor> cmp_sparse_indices,
                  const std::optional<Tensor> ori_block_table,
                  const std::optional<Tensor> cmp_block_table,
                  const std::optional<Tensor> cu_seqlens_q,
                  const std::optional<Tensor> cu_seqlens_ori_kv,
                  const std::optional<Tensor> cu_seqlens_cmp_kv,
                  const std::optional<Tensor> seqused_q,
                  const std::optional<Tensor> seqused_kv,
                  const std::optional<Tensor> sinks,
                  const std::optional<Tensor> metadata, double, int64_t,
                  int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                  std::string, std::string, bool return_softmax_lse,
                  Tensor output,
                  std::optional<Tensor> softmax_lse) const override {
    set_input(0, t_q_, q, "SparseAttnSharedkv q");
    ori_kv_cache_.BindInput(executor_, 1, ori_kv);
    cmp_kv_cache_.BindInput(executor_, 2, cmp_kv);
    ori_sparse_cache_.BindInput(executor_, 3, ori_sparse_indices);
    cmp_sparse_cache_.BindInput(executor_, 4, cmp_sparse_indices);
    ori_block_cache_.BindInput(executor_, 5, ori_block_table);
    cmp_block_cache_.BindInput(executor_, 6, cmp_block_table);
    qlens_cache_.BindInput(executor_, 7, cu_seqlens_q);
    ori_lens_cache_.BindInput(executor_, 8, cu_seqlens_ori_kv);
    cmp_lens_cache_.BindInput(executor_, 9, cu_seqlens_cmp_kv);
    seqused_q_cache_.BindInput(executor_, 10, seqused_q);
    seqused_kv_cache_.BindInput(executor_, 11, seqused_kv);
    sinks_cache_.BindInput(executor_, 12, sinks);
    metadata_cache_.BindInput(executor_, 13, metadata);
    ascend::CheckAcl(
        AclSetOutputTensorAddr(executor_, 0, t_output_, output.data()),
        "SparseAttnSharedkv output");
    // CANN requires an empty FP32 output descriptor even when LSE is disabled.
    ascend::CheckAcl(
        AclSetOutputTensorAddr(executor_, 1, t_lse_,
                               softmax_lse ? softmax_lse->data() : nullptr),
        "SparseAttnSharedkv lse");
    auto stream = static_cast<aclrtStream>(stream_);
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size_,
                                                    "sparse_attn_sharedkv");
    ascend::CheckAcl(
        aclnnSparseAttnSharedkv(arena.buf, workspace_size_, executor_, stream),
        "SparseAttnSharedkv execution");
  }

 private:
  void set_input(int index, aclTensor* tensor, const Tensor& value,
                 const char* name) const {
    if (tensor != nullptr) {
      ascend::CheckAcl(AclSetInputTensorAddr(executor_, index, tensor,
                                             const_cast<void*>(value.data())),
                       name);
    }
  }

  mutable ascend::AclTensorCache output_cache_;

  ascend::AclTensorCache lse_cache_;

  mutable ascend::AclTensorCache q_cache_;

  ascend::OptionalTensor ori_kv_cache_;

  ascend::OptionalTensor cmp_kv_cache_;

  ascend::OptionalTensor ori_sparse_cache_;

  ascend::OptionalTensor cmp_sparse_cache_;

  ascend::OptionalTensor ori_block_cache_;

  ascend::OptionalTensor cmp_block_cache_;

  ascend::OptionalTensor qlens_cache_;

  ascend::OptionalTensor ori_lens_cache_;

  ascend::OptionalTensor cmp_lens_cache_;

  ascend::OptionalTensor seqused_q_cache_;

  ascend::OptionalTensor seqused_kv_cache_;

  ascend::OptionalTensor sinks_cache_;

  ascend::OptionalTensor metadata_cache_;

  aclTensor* t_lse_{nullptr};
  aclTensor* t_output_{nullptr};

  aclTensor* t_q_{nullptr};

  double softmax_scale_;

  int64_t cmp_ratio_, ori_mask_mode_, cmp_mask_mode_, ori_kv_stride_,
      cmp_kv_stride_, ori_win_left_, ori_win_right_;

  std::string layout_q_, layout_kv_;

  bool return_softmax_lse_;

  mutable aclOpExecutor* executor_{nullptr};

  uint64_t workspace_size_{0};
};

}  // namespace infini::ops

#endif
