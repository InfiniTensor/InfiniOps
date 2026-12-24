#ifndef INFINI_OPS_ASCEND_PLE_GATE_KERNEL_H_
#define INFINI_OPS_ASCEND_PLE_GATE_KERNEL_H_

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#include "base/ple_gate.h"
#include "native/ascend/common.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<PleGate, Device::Type::kAscend> : public PleGate {
 public:
  Operator(const Tensor key, const Tensor value, const Tensor hidden,
           const Tensor norm_key_w, const Tensor norm_query_w,
           const Tensor norm_conv_w, float eps, Tensor gated, Tensor normed)
      : PleGate(key, value, hidden, norm_key_w, norm_query_w, norm_conv_w, eps,
                gated, normed) {
    const float eps_floor = 1e-6f;
    ascend::CheckAcl(aclrtMalloc(&eps_floor_dev_, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST),
                     "PleGate malloc eps_floor");
    ascend::CheckAcl(aclrtMemcpy(eps_floor_dev_, sizeof(float), &eps_floor,
                                 sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE),
                     "PleGate H2D eps_floor");
  }

  ~Operator() override {
    if (eps_floor_dev_ && ascend::IsAclRuntimeAlive()) {
      (void)aclrtFree(eps_floor_dev_);
      eps_floor_dev_ = nullptr;
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor key, const Tensor value, const Tensor hidden,
                  const Tensor norm_key_w, const Tensor norm_query_w,
                  const Tensor norm_conv_w, float eps, Tensor gated,
                  Tensor normed) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t rows = static_cast<int64_t>(hidden.size(0));
    const int64_t hidden_width = static_cast<int64_t>(hidden.size(1));
    const int64_t width = static_cast<int64_t>(value.size(1));
    if (rows <= 0 || hidden_width <= 0 || width <= 0) return;

    const int64_t groups = hidden_width / width;
    const int64_t key_stride = static_cast<int64_t>(key.stride(0));
    const int64_t val_stride = static_cast<int64_t>(value.stride(0));
    const float inv_sqrt_width = 1.0f / std::sqrt(static_cast<float>(width));
    const aclDataType adt = ascend::ToAclDtype(hidden.dtype());

    const size_t rgw_b = ascend::qwen4::Align256(static_cast<size_t>(rows * groups * width) * sizeof(float));
    const size_t rw_b = ascend::qwen4::Align256(static_cast<size_t>(rows * width) * sizeof(float));
    const size_t rg_b = ascend::qwen4::Align256(static_cast<size_t>(rows * groups) * sizeof(float));
    const size_t gw_b = ascend::qwen4::Align256(static_cast<size_t>(groups * width) * sizeof(float));

    // Buffers: k, q, tmp, gated_f32 (4 * rgw_b), v (rw_b), dot, sgn, mag (3 * rg_b), w (gw_b)
    auto& ws = ascend::GetWorkspacePool().Ensure(
        stream, 4 * rgw_b + rw_b + 3 * rg_b + gw_b, "qwen4_tmp");
    auto* ptr = static_cast<uint8_t*>(ws.buf);
    auto alloc = [&](size_t bytes) -> void* {
      void* p = ptr;
      ptr += bytes;
      return p;
    };

    void* k_p = alloc(rgw_b);
    void* q_p = alloc(rgw_b);
    void* tmp_p = alloc(rgw_b);
    void* gated_p = alloc(rgw_b);
    void* v_p = alloc(rw_b);
    void* dot_p = alloc(rg_b);
    void* sgn_p = alloc(rg_b);
    void* mag_p = alloc(rg_b);
    void* w_p = alloc(gw_b);

    auto t_k = ascend::qwen4::MakeContigTensor({rows, groups, width}, ACL_FLOAT, k_p);
    auto t_q = ascend::qwen4::MakeContigTensor({rows, groups, width}, ACL_FLOAT, q_p);
    auto t_tmp = ascend::qwen4::MakeContigTensor({rows, groups, width}, ACL_FLOAT, tmp_p);
    auto t_gated = ascend::qwen4::MakeContigTensor({rows, groups, width}, ACL_FLOAT, gated_p);
    auto t_v = ascend::qwen4::MakeContigTensor({rows, 1, width}, ACL_FLOAT, v_p);
    auto t_dot = ascend::qwen4::MakeContigTensor({rows, groups, 1}, ACL_FLOAT, dot_p);
    auto t_sgn = ascend::qwen4::MakeContigTensor({rows, groups, 1}, ACL_FLOAT, sgn_p);
    auto t_mag = ascend::qwen4::MakeContigTensor({rows, groups, 1}, ACL_FLOAT, mag_p);
    auto t_w = ascend::qwen4::MakeContigTensor({1, groups, width}, ACL_FLOAT, w_p);

    // Cast inputs to FP32
    {
      auto t_k_in = ascend::qwen4::MakeStridedTensor(
          {rows, groups, width}, {key_stride, width, 1}, adt, const_cast<void*>(key.data()));
      auto t_q_in = ascend::qwen4::MakeStridedTensor(
          {rows, groups, width}, {hidden_width, width, 1}, adt, const_cast<void*>(hidden.data()));
      auto t_v_in = ascend::qwen4::MakeStridedTensor(
          {rows, 1, width}, {val_stride, width, 1}, adt, const_cast<void*>(value.data()));
      if (hidden.dtype() == DataType::kFloat32) {
        ascend::qwen4::RunCopy(t_k, t_k_in, stream);
        ascend::qwen4::RunCopy(t_q, t_q_in, stream);
        ascend::qwen4::RunCopy(t_v, t_v_in, stream);
      } else {
        ascend::qwen4::RunCast(t_k_in, ACL_FLOAT, t_k, stream);
        ascend::qwen4::RunCast(t_q_in, ACL_FLOAT, t_q, stream);
        ascend::qwen4::RunCast(t_v_in, ACL_FLOAT, t_v, stream);
      }
    }

    auto apply_rmsnorm_1plusw = [&](ascend::qwen4::AclTensorGuard& t_x, const Tensor& w_t) {
      ascend::qwen4::RunMul(t_x, t_x, t_tmp, stream);
      ascend::qwen4::RunMean(t_tmp, {2}, true, ACL_FLOAT, t_dot, stream);
      ascend::qwen4::RunAdds(t_dot, eps, 1.0f, t_dot, stream);
      ascend::qwen4::RunRsqrt(t_dot, t_dot, stream);
      ascend::qwen4::RunMul(t_x, t_dot, t_x, stream);
      auto t_w_in = ascend::qwen4::MakeContigTensor({1, groups, width}, adt, const_cast<void*>(w_t.data()));
      if (w_t.dtype() == DataType::kFloat32) {
        ascend::qwen4::RunCopy(t_w, t_w_in, stream);
      } else {
        ascend::qwen4::RunCast(t_w_in, ACL_FLOAT, t_w, stream);
      }
      ascend::qwen4::RunAdds(t_w, 1.0f, 1.0f, t_w, stream);
      ascend::qwen4::RunMul(t_x, t_w, t_x, stream);
    };

    // 1. RMSNorm(key) * (1 + kw) and RMSNorm(hidden) * (1 + qw)
    apply_rmsnorm_1plusw(t_k, norm_key_w);
    apply_rmsnorm_1plusw(t_q, norm_query_w);

    // 2. dot = sum(k_r * q_r, dim=-1) * inv_sqrt_width
    ascend::qwen4::RunMul(t_k, t_q, t_tmp, stream);
    ascend::qwen4::RunReduceSum(t_tmp, {2}, true, ACL_FLOAT, t_dot, stream);
    ascend::qwen4::RunMuls(t_dot, inv_sqrt_width, t_dot, stream);

    // 3. gate = sigmoid(sign(d) * sqrt(max(|d|, 1e-6)))
    ascend::qwen4::RunSign(t_dot, t_sgn, stream);
    ascend::qwen4::RunAbs(t_dot, t_mag, stream);
    auto t_eps_floor = ascend::qwen4::MakeContigTensor({1, 1, 1}, ACL_FLOAT, eps_floor_dev_);
    ascend::qwen4::RunMaximum(t_mag, t_eps_floor, t_mag, stream);
    ascend::qwen4::RunSqrt(t_mag, t_mag, stream);
    ascend::qwen4::RunMul(t_sgn, t_mag, t_dot, stream);
    ascend::qwen4::RunSigmoid(t_dot, t_dot, stream);

    // 4. gated = gate * value
    ascend::qwen4::RunMul(t_dot, t_v, t_gated, stream);
    {
      auto t_gated_out = ascend::qwen4::MakeContigTensor({rows, groups, width}, adt, gated.data());
      if (gated.dtype() == DataType::kFloat32) {
        ascend::qwen4::RunCopy(t_gated_out, t_gated, stream);
      } else {
        ascend::qwen4::RunCast(t_gated, adt, t_gated_out, stream);
      }
    }

    // 5. normed = RMSNorm(gated) * (1 + norm_conv_w)
    apply_rmsnorm_1plusw(t_gated, norm_conv_w);
    {
      auto t_normed_out = ascend::qwen4::MakeContigTensor({rows, groups, width}, adt, normed.data());
      if (normed.dtype() == DataType::kFloat32) {
        ascend::qwen4::RunCopy(t_normed_out, t_gated, stream);
      } else {
        ascend::qwen4::RunCast(t_gated, adt, t_normed_out, stream);
      }
    }
  }

 private:
  void* eps_floor_dev_{nullptr};
};

}  // namespace infini::ops

#endif
