#ifndef INFINI_OPS_ASCEND_FUSED_GATED_DELTA_NET_GATING_KERNEL_H_
#define INFINI_OPS_ASCEND_FUSED_GATED_DELTA_NET_GATING_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#include "aclrtlaunch_qwen4_gdn_gating.h"
#include "base/fused_gated_delta_net_gating.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<FusedGatedDeltaNetGating, Device::Type::kAscend>
    : public FusedGatedDeltaNetGating {
 public:
  Operator(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float beta,
           float threshold, Tensor g, Tensor beta_output)
      : FusedGatedDeltaNetGating(A_log, a, b, dt_bias, beta, threshold, g,
                                 beta_output) {}

  bool capture_safe() const override { return true; }

  void operator()(Tensor A_log, Tensor a, Tensor b, Tensor dt_bias, float beta,
                  float threshold, Tensor g,
                  Tensor beta_output) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t B = static_cast<int64_t>(a.shape()[0]);
    const int64_t S = static_cast<int64_t>(a.shape()[1]);
    const int64_t H = static_cast<int64_t>(a.shape()[2]);
    const size_t N = static_cast<size_t>(B * S * H);
    if (N == 0) return;

    using GatingBridgeFn = int (*)(void*, void*, void*, void*, void*, void*,
                                   int64_t, int64_t, int64_t, int, int, int, int, void*);
    if (const char* path = std::getenv("INFINILM_GATING_BRIDGE")) {
      void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
      auto fn = h ? reinterpret_cast<GatingBridgeFn>(dlsym(h, "infinilm_gdn_gating")) : nullptr;
      if (fn != nullptr) {
        std::cerr << "GDN_BRIDGE_CALL B=" << B << " S=" << S << " H=" << H << std::endl;
        auto ret = fn(const_cast<void*>(a.data()), const_cast<void*>(b.data()),
                      const_cast<void*>(A_log.data()), const_cast<void*>(dt_bias.data()),
                      g.data(), beta_output.data(), B, S, H,
                      a.dtype() == DataType::kFloat32, b.dtype() == DataType::kFloat32,
                      A_log.dtype() == DataType::kFloat32, dt_bias.dtype() == DataType::kFloat32,
                      stream);
        ascend::CheckAcl(ret, "GDN gating bridge execution");
        return;
      } else {
        std::cerr << "GDN_BRIDGE_SYMBOL_MISSING" << std::endl;
      }
    }
    auto is_bf16_or_f32 = [](DataType dt) {
      return dt == DataType::kBFloat16 || dt == DataType::kFloat32;
    };
    if (H == 8 && B == 1 && S == 1 && a.strides()[2] == 1 &&
        b.strides()[2] == 1 && g.IsContiguous() &&
        beta_output.IsContiguous() && A_log.IsContiguous() &&
        dt_bias.IsContiguous() && a.dtype() == b.dtype() &&
        is_bf16_or_f32(a.dtype()) && is_bf16_or_f32(A_log.dtype()) &&
        is_bf16_or_f32(dt_bias.dtype()) && is_bf16_or_f32(g.dtype()) &&
        is_bf16_or_f32(beta_output.dtype())) {
      const int64_t num_tiles = (static_cast<int64_t>(N) + 63) / 64;
      const uint32_t block_dim =
          static_cast<uint32_t>(std::min<int64_t>(48, num_tiles));
      const auto ret = aclrtlaunch_qwen4_gdn_gating(
          block_dim, stream, const_cast<void*>(A_log.data()),
          const_cast<void*>(a.data()), const_cast<void*>(b.data()),
          const_cast<void*>(dt_bias.data()), g.data(), beta_output.data(),
          static_cast<int64_t>(N), S, H, beta, threshold,
          (A_log.dtype() == DataType::kFloat32) ? 1 : 0,
          (dt_bias.dtype() == DataType::kFloat32) ? 1 : 0,
          (a.dtype() == DataType::kFloat32) ? 1 : 0,
          (g.dtype() == DataType::kFloat32) ? 1 : 0,
          (beta_output.dtype() == DataType::kFloat32) ? 1 : 0,
          static_cast<int64_t>(a.strides()[0]),
          static_cast<int64_t>(a.strides()[1]),
          static_cast<int64_t>(b.strides()[0]),
          static_cast<int64_t>(b.strides()[1]));
      ascend::CheckAcl(ret, "qwen4_gdn_gating execution");
      return;
    }

    const size_t n_f32 = ascend::qwen4::Align256(N * sizeof(float));
    const size_t h_f32 =
        ascend::qwen4::Align256(static_cast<size_t>(H) * sizeof(float));
    auto& tmp = ascend::GetWorkspacePool().Ensure(stream, 5 * n_f32 + 4 * h_f32,
                                                  "qwen4_tmp");
    auto* base = static_cast<uint8_t*>(tmp.buf);
    void* a_f32_p = base;
    void* x_f32_p = base + n_f32;
    void* sp_f32_p = base + 2 * n_f32;
    void* g_f32_p = base + 3 * n_f32;
    void* b_f32_p = base + 4 * n_f32;
    void* dt_f32_p = base + 5 * n_f32;
    void* A_f32_p = base + 5 * n_f32 + h_f32;
    void* expA_p = base + 5 * n_f32 + 2 * h_f32;
    void* negExpA_p = base + 5 * n_f32 + 3 * h_f32;

    ascend::qwen4::AclTensorGuard t_a(ascend::BuildAclTensor(a));
    ascend::qwen4::AclTensorGuard t_b(ascend::BuildAclTensor(b));
    ascend::qwen4::AclTensorGuard t_g(ascend::BuildAclTensor(g));
    ascend::qwen4::AclTensorGuard t_bo(ascend::BuildAclTensor(beta_output));
    auto t_dt_raw = ascend::qwen4::MakeContigTensor(
        {1, 1, H}, ascend::ToAclDtype(dt_bias.dtype()),
        const_cast<void*>(dt_bias.data()));
    auto t_A_raw = ascend::qwen4::MakeContigTensor(
        {1, 1, H}, ascend::ToAclDtype(A_log.dtype()),
        const_cast<void*>(A_log.data()));

    auto t_a_f32 = ascend::qwen4::MakeContigTensor({B, S, H}, ACL_FLOAT, a_f32_p);
    auto t_x_f32 = ascend::qwen4::MakeContigTensor({B, S, H}, ACL_FLOAT, x_f32_p);
    auto t_sp_f32 =
        ascend::qwen4::MakeContigTensor({B, S, H}, ACL_FLOAT, sp_f32_p);
    auto t_g_f32 = ascend::qwen4::MakeContigTensor({B, S, H}, ACL_FLOAT, g_f32_p);
    auto t_dt_f32 =
        ascend::qwen4::MakeContigTensor({1, 1, H}, ACL_FLOAT, dt_f32_p);
    auto t_A_f32 =
        ascend::qwen4::MakeContigTensor({1, 1, H}, ACL_FLOAT, A_f32_p);
    auto t_expA = ascend::qwen4::MakeContigTensor({1, 1, H}, ACL_FLOAT, expA_p);
    auto t_negExpA =
        ascend::qwen4::MakeContigTensor({1, 1, H}, ACL_FLOAT, negExpA_p);

    ascend::qwen4::RunCast(t_a, ACL_FLOAT, t_a_f32, stream);
    ascend::qwen4::RunCast(t_dt_raw, ACL_FLOAT, t_dt_f32, stream);
    ascend::qwen4::RunAdd(t_a_f32, t_dt_f32, 1.0f, t_x_f32, stream);
    ascend::qwen4::RunSoftplus(t_x_f32, beta, threshold, t_sp_f32, stream);

    ascend::qwen4::RunCast(t_A_raw, ACL_FLOAT, t_A_f32, stream);
    ascend::qwen4::RunExp(t_A_f32, t_expA, stream);
    ascend::qwen4::RunNeg(t_expA, t_negExpA, stream);

    if (g.dtype() == DataType::kFloat32) {
      ascend::qwen4::RunMul(t_negExpA, t_sp_f32, t_g, stream);
    } else {
      ascend::qwen4::RunMul(t_negExpA, t_sp_f32, t_g_f32, stream);
      ascend::qwen4::RunCast(t_g_f32, ascend::ToAclDtype(g.dtype()), t_g,
                             stream);
    }

    if (b.dtype() == beta_output.dtype()) {
      ascend::qwen4::RunSigmoid(t_b, t_bo, stream);
    } else {
      auto t_b_f32 =
          ascend::qwen4::MakeContigTensor({B, S, H}, ACL_FLOAT, b_f32_p);
      ascend::qwen4::RunCast(t_b, ACL_FLOAT, t_b_f32, stream);
      ascend::qwen4::RunSigmoid(t_b_f32, t_g_f32, stream);
      ascend::qwen4::RunCast(t_g_f32, ascend::ToAclDtype(beta_output.dtype()),
                             t_bo, stream);
    }
  }
};

}  // namespace infini::ops

#endif
