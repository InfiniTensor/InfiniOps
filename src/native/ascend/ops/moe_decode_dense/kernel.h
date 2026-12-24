#ifndef INFINI_OPS_ASCEND_MOE_DECODE_DENSE_KERNEL_H_
#define INFINI_OPS_ASCEND_MOE_DECODE_DENSE_KERNEL_H_

#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_add.h"
#include "aclnnop/aclnn_matmul.h"
#include "aclnnop/aclnn_swi_glu.h"
#include "base/moe_decode_dense.h"
#include "native/ascend/common.h"
#include "native/ascend/data_type_.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<MoeDecodeDense, Device::Type::kAscend> : public MoeDecodeDense {
 public:
  Operator(const Tensor hidden, const Tensor w13, const Tensor w2,
           const Tensor topk_weights, const Tensor topk_ids, Tensor out,
           Tensor act)
      : MoeDecodeDense(hidden, w13, w2, topk_weights, topk_ids, out, act) {}

  bool capture_safe() const override { return false; }

  void operator()(const Tensor hidden, const Tensor w13, const Tensor w2,
                  const Tensor topk_weights, const Tensor topk_ids, Tensor out,
                  Tensor act) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const size_t tokens = hidden.size(0);
    const size_t H = hidden.size(1);
    const size_t E = w13.size(0);
    const size_t I = w2.size(2);
    const size_t K = topk_ids.size(1);
    const DataType dt = hidden.dtype();
    const aclDataType acl_dt = ascend::ToAclDtype(dt);
    const size_t elem = ascend::qwen4::ElemBytes(dt);

    ascend::CheckAcl(
        aclrtMemsetAsync(out.data(), out.numel() * elem, 0, out.numel() * elem,
                         stream),
        "MoeDecodeDense memset out");
    if (tokens == 0) return;

    auto ids_h = ascend::qwen4::ReadIndices(topk_ids, stream);
    const DataType w_dt = topk_weights.dtype();
    auto w_bytes = ascend::qwen4::CopyD2HBytes(
        topk_weights.data(),
        topk_weights.numel() * ascend::qwen4::ElemBytes(w_dt), stream);

    auto& gate_up_arena = ascend::GetWorkspacePool().Ensure(
        stream, 2 * I * elem, "moe_decode_gate_up");
    auto& y_arena = ascend::GetWorkspacePool().Ensure(
        stream, H * elem, "moe_decode_y_tmp");

    int64_t x_dims[2] = {1, static_cast<int64_t>(H)};
    int64_t x_st[2] = {static_cast<int64_t>(H), 1};
    int64_t x_stor[1] = {static_cast<int64_t>(H)};

    int64_t w13_dims[2] = {static_cast<int64_t>(H), static_cast<int64_t>(2 * I)};
    int64_t w13_st[2] = {1, static_cast<int64_t>(H)};
    int64_t w13_stor[1] = {static_cast<int64_t>(2 * I * H)};

    int64_t gu_dims[2] = {1, static_cast<int64_t>(2 * I)};
    int64_t gu_st[2] = {static_cast<int64_t>(2 * I), 1};
    int64_t gu_stor[1] = {static_cast<int64_t>(2 * I)};

    int64_t act_dims[2] = {1, static_cast<int64_t>(I)};
    int64_t act_st[2] = {static_cast<int64_t>(I), 1};
    int64_t act_stor[1] = {static_cast<int64_t>(I)};

    int64_t w2_dims[2] = {static_cast<int64_t>(I), static_cast<int64_t>(H)};
    int64_t w2_st[2] = {1, static_cast<int64_t>(I)};
    int64_t w2_stor[1] = {static_cast<int64_t>(H * I)};

    const auto* hidden_base = static_cast<const uint8_t*>(hidden.data());
    const auto* w13_base = static_cast<const uint8_t*>(w13.data());
    const auto* w2_base = static_cast<const uint8_t*>(w2.data());
    auto* act_base = static_cast<uint8_t*>(act.data());
    auto* out_base = static_cast<uint8_t*>(out.data());

    for (size_t t = 0; t < tokens; ++t) {
      void* x_ptr = const_cast<uint8_t*>(hidden_base + t * H * elem);
      void* out_ptr = out_base + t * H * elem;
      aclTensor* t_x = aclCreateTensor(x_dims, 2, acl_dt, x_st, 0,
                                       ACL_FORMAT_ND, x_stor, 1, x_ptr);
      aclTensor* t_out = aclCreateTensor(x_dims, 2, acl_dt, x_st, 0,
                                         ACL_FORMAT_ND, x_stor, 1, out_ptr);
      aclTensor* t_gu = aclCreateTensor(gu_dims, 2, acl_dt, gu_st, 0,
                                        ACL_FORMAT_ND, gu_stor, 1,
                                        gate_up_arena.buf);
      aclTensor* t_y = aclCreateTensor(x_dims, 2, acl_dt, x_st, 0,
                                       ACL_FORMAT_ND, x_stor, 1, y_arena.buf);

      for (size_t r = 0; r < K; ++r) {
        const int64_t e = ids_h[t * K + r];
        if (e < 0 || static_cast<size_t>(e) >= E) continue;
        float weight = ascend::qwen4::LoadScalar(w_bytes.data(), t * K + r, w_dt);
        void* w13_ptr = const_cast<uint8_t*>(
            w13_base + static_cast<size_t>(e) * (2 * I * H) * elem);
        void* w2_ptr = const_cast<uint8_t*>(
            w2_base + static_cast<size_t>(e) * (H * I) * elem);
        void* act_ptr = act_base + (t * K + r) * I * elem;

        aclTensor* t_w13 = aclCreateTensor(w13_dims, 2, acl_dt, w13_st, 0,
                                           ACL_FORMAT_ND, w13_stor, 1, w13_ptr);
        aclTensor* t_act = aclCreateTensor(act_dims, 2, acl_dt, act_st, 0,
                                           ACL_FORMAT_ND, act_stor, 1, act_ptr);
        aclTensor* t_w2 = aclCreateTensor(w2_dims, 2, acl_dt, w2_st, 0,
                                          ACL_FORMAT_ND, w2_stor, 1, w2_ptr);

        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        ascend::CheckAcl(
            aclnnMatmulGetWorkspaceSize(t_x, t_w13, t_gu, 1, &ws, &exec),
            "MoeDecodeDense w13 ws");
        auto& ws1 = ascend::GetWorkspacePool().Ensure(stream, ws, "moe_ws1");
        ascend::CheckAcl(aclnnMatmul(ws1.buf, ws, exec, stream),
                         "MoeDecodeDense w13 run");

        ws = 0;
        exec = nullptr;
        ascend::CheckAcl(
            aclnnSwiGluGetWorkspaceSize(t_gu, -1, t_act, &ws, &exec),
            "MoeDecodeDense swiglu ws");
        auto& ws2 = ascend::GetWorkspacePool().Ensure(stream, ws, "moe_ws2");
        ascend::CheckAcl(aclnnSwiGlu(ws2.buf, ws, exec, stream),
                         "MoeDecodeDense swiglu run");

        ws = 0;
        exec = nullptr;
        ascend::CheckAcl(
            aclnnMatmulGetWorkspaceSize(t_act, t_w2, t_y, 1, &ws, &exec),
            "MoeDecodeDense w2 ws");
        auto& ws3 = ascend::GetWorkspacePool().Ensure(stream, ws, "moe_ws3");
        ascend::CheckAcl(aclnnMatmul(ws3.buf, ws, exec, stream),
                         "MoeDecodeDense w2 run");

        aclScalar* alpha = aclCreateScalar(&weight, ACL_FLOAT);
        ws = 0;
        exec = nullptr;
        ascend::CheckAcl(
            aclnnInplaceAddGetWorkspaceSize(t_out, t_y, alpha, &ws, &exec),
            "MoeDecodeDense add ws");
        auto& ws4 = ascend::GetWorkspacePool().Ensure(stream, ws, "moe_ws4");
        ascend::CheckAcl(aclnnInplaceAdd(ws4.buf, ws, exec, stream),
                         "MoeDecodeDense add run");

        aclDestroyScalar(alpha);
        aclDestroyTensor(t_w13);
        aclDestroyTensor(t_act);
        aclDestroyTensor(t_w2);
      }
      aclDestroyTensor(t_x);
      aclDestroyTensor(t_out);
      aclDestroyTensor(t_gu);
      aclDestroyTensor(t_y);
    }
  }
};

}  // namespace infini::ops

#endif
