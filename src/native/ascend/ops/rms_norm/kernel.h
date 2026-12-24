#ifndef INFINI_OPS_ASCEND_RMS_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_RMS_NORM_KERNEL_H_

#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_copy.h"
#include "aclnn_rms_norm.h"
#include "aclnnop/aclnn_cast.h"
#include "base/rms_norm.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<RmsNorm, Device::Type::kAscend> : public RmsNorm {
 public:
  using RmsBridgeFn = int (*)(void*, void*, void*, int64_t, int64_t, float,
                              int, void*);
  static bool supports(const Tensor input, const Tensor weight, float,
                       const Tensor out) {
    return Valid(input, weight, out) && input.ndim() >= 2 &&
           input.strides().back() == 1 && out.strides().back() == 1;
  }

  Operator(const Tensor input, const Tensor weight, float eps, Tensor out)
      : RmsNorm(input, weight, eps, out), weight_cache_(weight), eps_(eps) {
    const char* bridge_path = std::getenv("INFINILM_RMS_BRIDGE");
    if (bridge_path != nullptr && *bridge_path != '\0') {
      void* handle = dlopen(bridge_path, RTLD_NOW | RTLD_LOCAL);
      if (handle != nullptr) {
        rms_bridge_ = reinterpret_cast<RmsBridgeFn>(
            dlsym(handle, "infinilm_npu_rms_norm"));
      }
      if (rms_bridge_ != nullptr) {
        bridge_enabled_ = true;
        logical_rows_ = input.numel() / dim_;
        return;
      }
    }
    assert(ndim_ >= 2 && "`RmsNorm` Ascend path requires rank >= 2");
    assert(input.strides().back() == 1 && out.strides().back() == 1 &&
           "`RmsNorm` Ascend path requires a contiguous last dimension");

    needs_input_staging_ = !input.IsContiguous();
    needs_out_staging_ = !out.IsContiguous();
    logical_rows_ = input.numel() / dim_;
    tensor_bytes_ = input.numel() * kDataTypeToSize.at(input.dtype());

    std::vector<int64_t> input_shape(input.shape().begin(),
                                     input.shape().end());
    std::vector<int64_t> out_shape(out.shape().begin(), out.shape().end());
    if (needs_input_staging_) {
      strided_in_cache_ = ascend::AclTensorCache(input);
      norm_in_cache_ = ascend::AclTensorCache(
          input_shape, ascend::ToAclDtype(input.dtype()), nullptr);
    } else {
      norm_in_cache_ = ascend::AclTensorCache(input);
    }
    if (needs_out_staging_) {
      strided_out_cache_ = ascend::AclTensorCache(out);
      norm_out_cache_ = ascend::AclTensorCache(
          out_shape, ascend::ToAclDtype(out.dtype()), nullptr);
    } else {
      norm_out_cache_ = ascend::AclTensorCache(out);
    }

    needs_weight_cast_ =
        input.dtype() != weight.dtype() && weight.dtype() != DataType::kFloat32;
    if (needs_weight_cast_) {
      auto fp32_bytes = static_cast<size_t>(dim_) * sizeof(float);
      auto ret = aclrtMalloc(&weight_fp32_data_, fp32_bytes,
                             ACL_MEM_MALLOC_NORMAL_ONLY);
      ascend::CheckAcl(ret, "RmsNorm cast weight allocation");
      weight_fp32_cache_ = ascend::AclTensorCache({static_cast<int64_t>(dim_)},
                                                  ACL_FLOAT, weight_fp32_data_);
    }

    rstd_shape_ = input_shape;
    rstd_shape_.back() = 1;
    rstd_strides_.resize(rstd_shape_.size());
    int64_t rstd_stride = 1;
    for (int64_t axis = static_cast<int64_t>(rstd_shape_.size()) - 1; axis >= 0;
         --axis) {
      rstd_strides_[axis] = rstd_stride;
      rstd_stride *= rstd_shape_[axis];
    }
    rstd_size_ = logical_rows_ * sizeof(float);

    // Follow InfiniCore's proven ACLNN path: prepare one repeatable executor
    // from stable tensor metadata. Runtime calls only rebind data addresses.
    auto t_in = norm_in_cache_.get(nullptr);
    auto t_out = norm_out_cache_.get(nullptr);
    aclTensor* t_weight;
    if (needs_weight_cast_) {
      auto t_weight_src = weight_cache_.get(nullptr);
      auto t_weight_dst = weight_fp32_cache_.get(weight_fp32_data_);
      ascend::CheckAcl(
          aclnnCastGetWorkspaceSize(t_weight_src, ACL_FLOAT, t_weight_dst,
                                    &cast_ws_, &cast_exec_),
          "RmsNorm weight cast workspace query");
      ascend::CheckAcl(aclSetAclOpExecutorRepeatable(cast_exec_),
                       "RmsNorm repeatable cast executor");
      t_weight = t_weight_dst;
    } else {
      t_weight = weight_cache_.get(nullptr);
    }

    rstd_tensor_ = aclCreateTensor(
        rstd_shape_.data(), static_cast<int64_t>(rstd_shape_.size()), ACL_FLOAT,
        rstd_strides_.data(), 0, ACL_FORMAT_ND, rstd_shape_.data(),
        static_cast<int64_t>(rstd_shape_.size()), nullptr);
    assert(rstd_tensor_ != nullptr && "`RmsNorm` rstd tensor creation failed.");
    ascend::CheckAcl(
        aclnnRmsNormGetWorkspaceSize(t_in, t_weight, eps, t_out, rstd_tensor_,
                                     &ws_size_, &executor_),
        "RmsNorm workspace query");
    ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor_),
                     "RmsNorm repeatable executor");
    total_workspace_size_ = ws_size_ + rstd_size_;
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;

    norm_in_cache_.release();
    weight_cache_.release();
    norm_out_cache_.release();
    weight_fp32_cache_.release();
    if (weight_fp32_data_) {
      ascend::CheckAcl(aclrtFree(weight_fp32_data_),
                       "RmsNorm cast weight release");
    }
    // `rstd_tensor_` leaks with the executor at shutdown (see `64c367c`).
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    if (bridge_enabled_) {
      if (rms_bridge_(const_cast<void*>(input.data()),
                      const_cast<void*>(weight.data()), out.data(),
                      logical_rows_, dim_, eps_,
                      weight.dtype() == DataType::kFloat32 ? 1 : 0, stream) != 0) {
        throw std::runtime_error("NPU RMSNorm bridge failed");
      }
      return;
    }
    void* input_data = const_cast<void*>(input.data());
    void* out_data = out.data();

    if (needs_input_staging_) {
      auto& staging = ascend::GetWorkspacePool().Ensure(stream, tensor_bytes_,
                                                        "rms_norm_input");
      CopyTensor(norm_in_cache_.get(staging.buf),
                 strided_in_cache_.get(const_cast<void*>(input.data())),
                 stream);
      input_data = staging.buf;
    }
    if (needs_out_staging_) {
      auto& staging = ascend::GetWorkspacePool().Ensure(stream, tensor_bytes_,
                                                        "rms_norm_output");
      out_data = staging.buf;
    }

    auto t_in = norm_in_cache_.get(input_data);
    auto t_out = norm_out_cache_.get(out_data);
    aclTensor* t_weight;
    void* weight_data;

    if (needs_weight_cast_) {
      auto t_weight_src = weight_cache_.get(const_cast<void*>(weight.data()));
      auto t_weight_dst = weight_fp32_cache_.get(weight_fp32_data_);
      ascend::CheckAcl(AclSetTensorAddr(cast_exec_, 0, t_weight_src,
                                        const_cast<void*>(weight.data())),
                       "RmsNorm cast input address");
      ascend::CheckAcl(
          AclSetTensorAddr(cast_exec_, 1, t_weight_dst, weight_fp32_data_),
          "RmsNorm cast output address");
      auto& cast_arena = ascend::GetWorkspacePool().Ensure(stream, cast_ws_);
      ascend::CheckAcl(aclnnCast(cast_arena.buf, cast_ws_, cast_exec_, stream),
                       "RmsNorm weight cast execution");
      t_weight = t_weight_dst;
      weight_data = weight_fp32_data_;
    } else {
      t_weight = weight_cache_.get(const_cast<void*>(weight.data()));
      weight_data = const_cast<void*>(weight.data());
    }

    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, total_workspace_size_, "rms_norm");
    auto* rstd_data = static_cast<uint8_t*>(arena.buf) + ws_size_;
    ascend::CheckAcl(aclSetRawTensorAddr(rstd_tensor_, rstd_data),
                     "RmsNorm rstd address");

    ascend::CheckAcl(AclSetTensorAddr(executor_, 0, t_in, input_data),
                     "RmsNorm input address");
    ascend::CheckAcl(AclSetTensorAddr(executor_, 1, t_weight, weight_data),
                     "RmsNorm weight address");
    ascend::CheckAcl(AclSetTensorAddr(executor_, 2, t_out, out_data),
                     "RmsNorm output address");
    ascend::CheckAcl(AclSetTensorAddr(executor_, 3, rstd_tensor_, rstd_data),
                     "RmsNorm rstd output address");
    ascend::CheckAcl(aclnnRmsNorm(arena.buf, ws_size_, executor_, stream),
                     "RmsNorm execution");

    if (needs_out_staging_) {
      CopyTensor(strided_out_cache_.get(out.data()), t_out, stream);
    }
  }

 private:
  void CopyTensor(aclTensor* dst, const aclTensor* src,
                  aclrtStream stream) const {
    // CANN consumes copy executors even when marked repeatable.
    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
    auto status =
        aclnnInplaceCopyGetWorkspaceSize(dst, src, &workspace_size, &executor);
    ascend::CheckAcl(status, "RmsNorm copy workspace query");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size,
                                                    "rms_norm_copy");
    status = aclnnInplaceCopy(arena.buf, workspace_size, executor, stream);
    ascend::CheckAcl(status, "RmsNorm staging copy");
  }

  mutable ascend::AclTensorCache strided_in_cache_;

  mutable ascend::AclTensorCache strided_out_cache_;

  mutable ascend::AclTensorCache norm_in_cache_;
  mutable ascend::AclTensorCache weight_cache_;
  mutable ascend::AclTensorCache norm_out_cache_;
  mutable ascend::AclTensorCache weight_fp32_cache_;
  bool bridge_enabled_{false};
  RmsBridgeFn rms_bridge_{nullptr};
  float eps_{0.0f};
  bool needs_input_staging_{false};
  bool needs_out_staging_{false};
  bool needs_weight_cast_{false};
  int64_t logical_rows_{0};
  uint64_t tensor_bytes_{0};
  void* weight_fp32_data_{nullptr};
  mutable aclOpExecutor* cast_exec_{nullptr};
  mutable uint64_t cast_ws_{0};
  mutable aclOpExecutor* executor_{nullptr};
  mutable uint64_t ws_size_{0};
  std::vector<int64_t> rstd_shape_;
  std::vector<int64_t> rstd_strides_;
  uint64_t rstd_size_{0};
  uint64_t total_workspace_size_{0};
  mutable aclTensor* rstd_tensor_{nullptr};
};

}  // namespace infini::ops

#endif
