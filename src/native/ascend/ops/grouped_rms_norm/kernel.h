#ifndef INFINI_OPS_ASCEND_GROUPED_RMS_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_GROUPED_RMS_NORM_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "aclrtlaunch_qwen4_hc_combine_rmsnorm_bf16.h"
#include "base/grouped_rms_norm.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<GroupedRmsNorm, Device::Type::kAscend> : public GroupedRmsNorm {
 public:
  Operator(const Tensor input, const Tensor weight, double eps,
           size_t group_size, Tensor out)
      : GroupedRmsNorm(input, weight, eps, group_size, out),
        group_size_(group_size) {
    const size_t norm_size = input.shape().empty() ? 0 : input.shape().back();
    const bool use_fused_ascendc = false &&
        input.dtype() == DataType::kBFloat16 &&
        out.dtype() == DataType::kBFloat16 &&
        (weight.dtype() == DataType::kBFloat16 ||
         weight.dtype() == DataType::kFloat32) &&
        group_size > 0 && group_size <= 4096 && (group_size % 64 == 0) &&
        norm_size >= group_size && (norm_size % group_size == 0) &&
        (weight.numel() == group_size || weight.numel() == norm_size);
    if (!use_fused_ascendc && weight.numel() != group_size && group_size > 0) {
      const DataType dt = input.dtype();
      const size_t elem = ascend::qwen4::ElemBytes(dt);
      const size_t bytes = group_size * elem;
      std::vector<uint8_t> ones_h(bytes);
      for (size_t i = 0; i < group_size; ++i) {
        ascend::qwen4::StoreScalar(ones_h.data(), i, dt, 1.0f);
      }
      ascend::CheckAcl(
          aclrtMalloc(&ones_dev_, bytes, ACL_MEM_MALLOC_NORMAL_ONLY),
          "GroupedRmsNorm ones_dev malloc");
      ascend::CheckAcl(
          aclrtMemcpy(ones_dev_, bytes, ones_h.data(), bytes,
                      ACL_MEMCPY_HOST_TO_DEVICE),
          "GroupedRmsNorm ones_dev H2D");
    }
  }

  ~Operator() {
    if (ones_dev_ && ascend::IsAclRuntimeAlive()) {
      aclrtFree(ones_dev_);
      ones_dev_ = nullptr;
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight, double eps,
                  size_t group_size, Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const size_t total = out.numel();
    if (total == 0) return;

    const DataType dt = input.dtype();
    const DataType w_dt = weight.dtype();
    const size_t norm_size = input.shape().back();
    const size_t rows = total / norm_size;
    const size_t num_groups = total / group_size;

    if (false && dt == DataType::kBFloat16 && out.dtype() == DataType::kBFloat16 &&
        (w_dt == DataType::kBFloat16 || w_dt == DataType::kFloat32) &&
        group_size > 0 && group_size <= 4096 && (group_size % 64 == 0) &&
        norm_size >= group_size && (norm_size % group_size == 0) &&
        (weight.numel() == group_size || weight.numel() == norm_size)) {
      const size_t hc_count = norm_size / group_size;
      const uint32_t block_dim = static_cast<uint32_t>(
          std::min<int64_t>(48, static_cast<int64_t>(num_groups)));
      const int64_t w_is_f32 = (w_dt == DataType::kFloat32) ? 1 : 0;
      const int64_t w_per_group = (weight.numel() == group_size) ? 1 : 0;
      const auto ret = aclrtlaunch_qwen4_hc_combine_rmsnorm_bf16(
          block_dim, stream, const_cast<void*>(input.data()), nullptr, nullptr,
          const_cast<void*>(weight.data()), nullptr, out.data(),
          static_cast<int64_t>(rows), static_cast<int64_t>(group_size),
          static_cast<int64_t>(hc_count), static_cast<float>(eps),
          /*has_combine=*/0, /*has_norm=*/1, w_is_f32, w_per_group);
      ascend::CheckAcl(ret, "qwen4_hc_combine_rmsnorm_bf16 norm-only");
      return;
    }

    const aclDataType adt = ascend::ToAclDtype(dt);
    const aclDataType w_adt = ascend::ToAclDtype(w_dt);
    const size_t elem = ascend::qwen4::ElemBytes(dt);
    const size_t rstd_bytes =
        ascend::qwen4::Align256(num_groups * sizeof(float));
    if (weight.numel() == group_size) {
      const size_t w_cast_bytes =
          (w_dt != dt && w_dt != DataType::kFloat32)
              ? ascend::qwen4::Align256(group_size * sizeof(float))
              : 0;
      auto& tmp = ascend::GetWorkspacePool().Ensure(
          stream, rstd_bytes + w_cast_bytes, "qwen4_tmp");
      auto* base = static_cast<uint8_t*>(tmp.buf);
      auto t_x = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(num_groups), static_cast<int64_t>(group_size)},
          adt, const_cast<void*>(input.data()));
      auto t_y = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(num_groups), static_cast<int64_t>(group_size)},
          adt, out.data());
      auto t_rstd = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(num_groups), 1}, ACL_FLOAT, base);
      auto t_w_raw = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(group_size)}, w_adt,
          const_cast<void*>(weight.data()));
      if (w_cast_bytes > 0) {
        auto t_w_fp32 = ascend::qwen4::MakeContigTensor(
            {static_cast<int64_t>(group_size)}, ACL_FLOAT, base + rstd_bytes);
        ascend::qwen4::RunCast(t_w_raw, ACL_FLOAT, t_w_fp32, stream);
        ascend::qwen4::RunRmsNorm(t_x, t_w_fp32, eps, t_y, t_rstd, stream);
      } else {
        ascend::qwen4::RunRmsNorm(t_x, t_w_raw, eps, t_y, t_rstd, stream);
      }
      return;
    }

    const size_t norm_bytes = ascend::qwen4::Align256(total * elem);
    const size_t w_cast_bytes =
        (w_dt != dt) ? ascend::qwen4::Align256(norm_size * elem) : 0;
    auto& tmp = ascend::GetWorkspacePool().Ensure(
        stream, rstd_bytes + norm_bytes + w_cast_bytes, "qwen4_tmp");
    auto* base = static_cast<uint8_t*>(tmp.buf);
    void* rstd_ptr = base;
    void* norm_ptr = base + rstd_bytes;
    void* w_cast_ptr = base + rstd_bytes + norm_bytes;

    auto t_ones = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(group_size)}, adt, ones_dev_);
    auto t_x = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(num_groups), static_cast<int64_t>(group_size)},
        adt, const_cast<void*>(input.data()));
    auto t_norm = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(num_groups), static_cast<int64_t>(group_size)},
        adt, norm_ptr);
    auto t_rstd = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(num_groups), 1}, ACL_FLOAT, rstd_ptr);
    ascend::qwen4::RunRmsNorm(t_x, t_ones, eps, t_norm, t_rstd, stream);

    auto t_norm2d = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(norm_size)}, adt,
        norm_ptr);
    auto t_out2d = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(norm_size)}, adt,
        out.data());
    if (w_dt != dt) {
      auto t_w_raw = ascend::qwen4::MakeContigTensor(
          {1, static_cast<int64_t>(norm_size)}, w_adt,
          const_cast<void*>(weight.data()));
      auto t_w_cast = ascend::qwen4::MakeContigTensor(
          {1, static_cast<int64_t>(norm_size)}, adt, w_cast_ptr);
      ascend::qwen4::RunCast(t_w_raw, adt, t_w_cast, stream);
      ascend::qwen4::RunMul(t_norm2d, t_w_cast, t_out2d, stream);
    } else {
      auto t_w = ascend::qwen4::MakeContigTensor(
          {1, static_cast<int64_t>(norm_size)}, adt,
          const_cast<void*>(weight.data()));
      ascend::qwen4::RunMul(t_norm2d, t_w, t_out2d, stream);
    }
  }

 private:
  size_t group_size_{0};
  void* ones_dev_{nullptr};
};

}  // namespace infini::ops

#endif
