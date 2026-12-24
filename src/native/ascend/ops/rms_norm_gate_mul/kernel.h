#ifndef INFINI_OPS_ASCEND_RMS_NORM_GATE_MUL_KERNEL_H_
#define INFINI_OPS_ASCEND_RMS_NORM_GATE_MUL_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#include "aclrtlaunch_qwen4_rms_norm_gate_mul_bf16.h"
#include "base/rms_norm_gate_mul.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<RmsNormGateMul, Device::Type::kAscend> : public RmsNormGateMul {
 public:
  Operator(const Tensor input, const Tensor weight, const Tensor gate,
           float eps, bool sigmoid_gate, Tensor out)
      : RmsNormGateMul(input, weight, gate, eps, sigmoid_gate, out) {}

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor weight, const Tensor gate,
                  float eps, bool sigmoid_gate, Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const size_t dim = input.shape().back();
    const size_t rows = input.numel() / dim;
    if (rows == 0) return;

    const DataType dt = input.dtype();
    const DataType w_dt = weight.dtype();

    if (dt == DataType::kBFloat16 && gate.dtype() == DataType::kBFloat16 &&
        out.dtype() == DataType::kBFloat16 &&
        (w_dt == DataType::kBFloat16 || w_dt == DataType::kFloat32) &&
        dim > 0 && dim <= 1024 && (dim % 64 == 0) && heads_ > 0 &&
        gate_group_stride_ >= 0 && gate_head_stride_ >= 0) {
      const uint32_t block_dim = static_cast<uint32_t>(
          std::min<int64_t>(48, static_cast<int64_t>(rows)));
      const int64_t w_is_f32 = (w_dt == DataType::kFloat32) ? 1 : 0;
      const auto ret = aclrtlaunch_qwen4_rms_norm_gate_mul_bf16(
          block_dim, stream, const_cast<void*>(input.data()),
          const_cast<void*>(weight.data()), const_cast<void*>(gate.data()),
          out.data(), static_cast<int64_t>(rows), static_cast<int64_t>(dim),
          static_cast<int64_t>(heads_), static_cast<int64_t>(gate_group_stride_),
          static_cast<int64_t>(gate_head_stride_), eps, sigmoid_gate ? 1 : 0,
          w_is_f32);
      ascend::CheckAcl(ret, "qwen4_rms_norm_gate_mul_bf16 execution");
      return;
    }

    const aclDataType adt = ascend::ToAclDtype(dt);
    const aclDataType w_adt = ascend::ToAclDtype(w_dt);
    const size_t elem = ascend::qwen4::ElemBytes(dt);

    const size_t rstd_bytes = ascend::qwen4::Align256(rows * sizeof(float));
    const size_t norm_bytes = ascend::qwen4::Align256(rows * dim * elem);
    const size_t act_bytes = norm_bytes;
    const size_t w_cast_bytes =
        (w_dt != dt && w_dt != DataType::kFloat32)
            ? ascend::qwen4::Align256(dim * sizeof(float))
            : 0;
    auto& tmp = ascend::GetWorkspacePool().Ensure(
        stream, rstd_bytes + norm_bytes + act_bytes + w_cast_bytes,
        "qwen4_tmp");
    auto* base = static_cast<uint8_t*>(tmp.buf);
    void* rstd_ptr = base;
    void* norm_ptr = base + rstd_bytes;
    void* act_ptr = base + rstd_bytes + norm_bytes;
    void* w_cast_ptr = base + rstd_bytes + norm_bytes + act_bytes;

    auto t_x = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(dim)}, adt,
        const_cast<void*>(input.data()));
    auto t_norm = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(dim)}, adt, norm_ptr);
    auto t_rstd = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), 1}, ACL_FLOAT, rstd_ptr);
    auto t_w_raw = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(dim)}, w_adt, const_cast<void*>(weight.data()));
    if (w_cast_bytes > 0) {
      auto t_w_fp32 = ascend::qwen4::MakeContigTensor(
          {static_cast<int64_t>(dim)}, ACL_FLOAT, w_cast_ptr);
      ascend::qwen4::RunCast(t_w_raw, ACL_FLOAT, t_w_fp32, stream);
      ascend::qwen4::RunRmsNorm(t_x, t_w_fp32, eps, t_norm, t_rstd, stream);
    } else {
      ascend::qwen4::RunRmsNorm(t_x, t_w_raw, eps, t_norm, t_rstd, stream);
    }

    const int64_t groups = static_cast<int64_t>(rows / heads_);
    auto t_gate = ascend::qwen4::MakeStridedTensor(
        {groups, static_cast<int64_t>(heads_), static_cast<int64_t>(dim)},
        {static_cast<int64_t>(gate_group_stride_),
         static_cast<int64_t>(gate_head_stride_), 1},
        adt, const_cast<void*>(gate.data()));
    auto t_act3d = ascend::qwen4::MakeContigTensor(
        {groups, static_cast<int64_t>(heads_), static_cast<int64_t>(dim)}, adt,
        act_ptr);
    if (sigmoid_gate) {
      ascend::qwen4::RunSigmoid(t_gate, t_act3d, stream);
    } else {
      ascend::qwen4::RunSilu(t_gate, t_act3d, stream);
    }

    auto t_act2d = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(dim)}, adt, act_ptr);
    auto t_out = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(dim)}, adt,
        out.data());
    ascend::qwen4::RunMul(t_norm, t_act2d, t_out, stream);
  }
};

}  // namespace infini::ops

#endif
