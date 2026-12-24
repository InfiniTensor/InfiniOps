#ifndef INFINI_OPS_ASCEND_MOE_FUSED_DENSE_KERNEL_H_
#define INFINI_OPS_ASCEND_MOE_FUSED_DENSE_KERNEL_H_

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclrtlaunch_qwen4_moe_mask_clamp_bf16.h"
#include "base/moe_fused_dense.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<MoeFusedDense, Device::Type::kAscend> : public MoeFusedDense {
 public:
  Operator(Tensor output, const Tensor hidden, const Tensor w13,
           const Tensor w2, const Tensor weights, const Tensor ids,
           const Tensor sorted, const Tensor experts, const Tensor total,
           size_t block_size,
           const std::optional<Tensor> bias1 = std::nullopt,
           const std::optional<Tensor> bias2 = std::nullopt)
      : MoeFusedDense(output, hidden, w13, w2, weights, ids, sorted, experts,
                      total, block_size, bias1, bias2) {}

  bool capture_safe() const override { return true; }

  void operator()(Tensor output, const Tensor hidden, const Tensor w13,
                  const Tensor w2, const Tensor weights, const Tensor ids,
                  const Tensor sorted, const Tensor experts, const Tensor total,
                  size_t block_size,
                  const std::optional<Tensor> bias1 = std::nullopt,
                  const std::optional<Tensor> bias2 = std::nullopt) const override {
    Invocation(output, hidden, w13, w2, weights, ids, sorted, experts, total,
               block_size, bias1, bias2);
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t tokens = static_cast<int64_t>(hidden.size(0));
    const int64_t H = static_cast<int64_t>(hidden.size(1));
    const int64_t E = static_cast<int64_t>(w13.size(0));
    const int64_t I = static_cast<int64_t>(w2.size(2));
    const int64_t K = static_cast<int64_t>(ids.size(1));
    if (tokens == 0) return;

    const int64_t M = tokens * K;
    const DataType dt = hidden.dtype();
    const aclDataType adt = ascend::ToAclDtype(dt);
    const size_t elem = ascend::qwen4::ElemBytes(dt);

    const bool fast_mask_clamp =
        (dt == DataType::kBFloat16) && weights.IsContiguous() &&
        (weights.dtype() == DataType::kBFloat16 ||
         weights.dtype() == DataType::kFloat32);

    const size_t mask_b = fast_mask_clamp ? 0 : ascend::qwen4::Align256(static_cast<size_t>(M));
    const size_t w_dt_b = ascend::qwen4::Align256(static_cast<size_t>(M) * elem);
    const size_t e_i32_b = ascend::qwen4::Align256(static_cast<size_t>(M) * sizeof(int32_t));
    const size_t exp_x_b = ascend::qwen4::Align256(static_cast<size_t>(M * H) * elem);
    const size_t row_idx_b = ascend::qwen4::Align256(static_cast<size_t>(M) * sizeof(int32_t));
    const size_t cnt_i64_b = ascend::qwen4::Align256(static_cast<size_t>(E) * sizeof(int64_t));
    const size_t gu_b = ascend::qwen4::Align256(static_cast<size_t>(M * 2 * I) * elem);
    const size_t act_b = ascend::qwen4::Align256(static_cast<size_t>(M * I) * elem);
    const size_t down_b = exp_x_b;

    const size_t total_tmp =
        mask_b + (fast_mask_clamp ? w_dt_b : 3 * w_dt_b) + 2 * e_i32_b +
        exp_x_b + row_idx_b + cnt_i64_b + gu_b + act_b + down_b;
    auto& tmp = ascend::GetWorkspacePool().Ensure(stream, total_tmp, "qwen4_moe_tmp");
    auto* ptr = static_cast<uint8_t*>(tmp.buf);
    auto alloc = [&](size_t bytes) -> void* {
      if (bytes == 0) return nullptr;
      void* p = ptr;
      ptr += bytes;
      return p;
    };

    void* mask_p = alloc(mask_b);
    void* mask_dt_p = fast_mask_clamp ? nullptr : alloc(w_dt_b);
    void* w_dt_p = fast_mask_clamp ? nullptr : alloc(w_dt_b);
    void* masked_w_p = alloc(w_dt_b);
    void* e_const_p = alloc(e_i32_b);
    void* clamped_id_p = alloc(e_i32_b);
    void* exp_x_p = alloc(exp_x_b);
    void* row_idx_p = alloc(row_idx_b);
    void* cnt_i64_p = alloc(cnt_i64_b);
    void* gu_p = alloc(gu_b);
    void* act_p = alloc(act_b);
    void* down_p = alloc(down_b);

    auto t_masked_w = ascend::qwen4::MakeContigTensor({tokens, K}, adt, masked_w_p);
    auto t_clamped_ids = ascend::qwen4::MakeContigTensor({tokens, K}, ACL_INT32, clamped_id_p);

    if (fast_mask_clamp) {
      const int64_t num_tiles = (M + 63) / 64;
      const uint32_t block_dim =
          static_cast<uint32_t>(std::min<int64_t>(48, num_tiles));
      const auto ret = aclrtlaunch_qwen4_moe_mask_clamp_bf16(
          block_dim, stream, const_cast<void*>(sorted.data()),
          const_cast<void*>(weights.data()), masked_w_p, clamped_id_p, M, E,
          (weights.dtype() == DataType::kFloat32) ? 1 : 0);
      ascend::CheckAcl(ret, "qwen4_moe_mask_clamp_bf16 execution");
    } else {
      auto t_local_ids = ascend::qwen4::MakeContigTensor(
          {tokens, K}, ACL_INT32, const_cast<void*>(sorted.data()));
      auto t_mask = ascend::qwen4::MakeContigTensor({tokens, K}, ACL_BOOL, mask_p);
      ascend::qwen4::RunGeScalarI32(t_local_ids, 0, t_mask, stream);

      auto t_mask_dt = ascend::qwen4::MakeContigTensor({tokens, K}, adt, mask_dt_p);
      ascend::qwen4::RunCast(t_mask, adt, t_mask_dt, stream);
      auto t_w_raw = ascend::qwen4::MakeContigTensor(
          {tokens, K}, ascend::ToAclDtype(weights.dtype()),
          const_cast<void*>(weights.data()));
      auto t_w_dt = ascend::qwen4::MakeContigTensor({tokens, K}, adt, w_dt_p);
      if (weights.dtype() == dt) {
        ascend::qwen4::RunCopy(t_w_dt, t_w_raw, stream);
      } else {
        ascend::qwen4::RunCast(t_w_raw, adt, t_w_dt, stream);
      }
      ascend::qwen4::RunMul(t_w_dt, t_mask_dt, t_masked_w, stream);

      auto t_e_const = ascend::qwen4::MakeContigTensor({tokens, K}, ACL_INT32, e_const_p);
      ascend::qwen4::RunFillScalarI32(t_e_const, static_cast<int32_t>(E), stream);
      ascend::qwen4::RunSWhere(t_mask, t_local_ids, t_e_const, t_clamped_ids, stream);
    }

    // 2. Permute & group tokens by local expert 0..E-1
    auto t_hidden = ascend::qwen4::MakeContigTensor({tokens, H}, adt, const_cast<void*>(hidden.data()));
    auto t_exp_x = ascend::qwen4::MakeContigTensor({M, H}, adt, exp_x_p);
    auto t_row_idx = ascend::qwen4::MakeContigTensor({M}, ACL_INT32, row_idx_p);
    auto t_cnt_i64 = ascend::qwen4::MakeContigTensor({E}, ACL_INT64, cnt_i64_p);
    auto t_exp_scale_m = ascend::qwen4::MakeContigTensor({M}, ACL_FLOAT, e_const_p);
    ascend::qwen4::RunMoeInitRoutingV3(
        t_hidden, t_clamped_ids, M, E + 1, {0, E},
        t_exp_x, t_row_idx, t_cnt_i64, t_exp_scale_m, stream);

    // 3. GroupedMatmul #1: expandedX [M, H] @ w13^T [E, H, 2I] -> gate_up [M, 2I]
    ascend::qwen4::RunGroupedMatmul(
        ascend::qwen4::MakeContigTensor({M, H}, adt, exp_x_p),
        ascend::qwen4::MakeStridedTensor(
            {E, H, 2 * I}, {2 * I * H, 1, H}, adt, const_cast<void*>(w13.data())),
        t_cnt_i64,
        ascend::qwen4::MakeContigTensor({M, 2 * I}, adt, gu_p),
        stream);

    // 4. SwiGLU: gate_up [M, 2I] -> act [M, I]
    auto t_gu = ascend::qwen4::MakeContigTensor({M, 2 * I}, adt, gu_p);
    auto t_act = ascend::qwen4::MakeContigTensor({M, I}, adt, act_p);
    ascend::qwen4::RunSwiGlu(t_gu, -1, t_act, stream);

    // 5. GroupedMatmul #2: act [M, I] @ w2^T [E, I, H] -> down [M, H]
    auto t_down = ascend::qwen4::MakeContigTensor({M, H}, adt, down_p);
    if (tokens > 1) {
      ascend::qwen4::RunFillScalar(t_down, 0.0f, stream);
    } else {
      ascend::CheckAcl(aclrtMemsetAsync(down_p, down_b, 0, M * H * elem, stream),
                       "MoeFusedDense zero down");
    }
    ascend::qwen4::RunGroupedMatmul(
        ascend::qwen4::MakeContigTensor({M, I}, adt, act_p),
        ascend::qwen4::MakeStridedTensor(
            {E, I, H}, {H * I, 1, I}, adt, const_cast<void*>(w2.data())),
        t_cnt_i64,
        ascend::qwen4::MakeContigTensor({M, H}, adt, down_p),
        stream);

    // 6. Unpermute & weighted sum: down [M, H] -> output [tokens, H]

    auto t_out = ascend::qwen4::MakeContigTensor({tokens, H}, adt, output.data());
    ascend::qwen4::RunMoeTokenUnpermute(t_down, t_row_idx, t_masked_w, t_out, stream);
  }
};

}  // namespace infini::ops

#endif
