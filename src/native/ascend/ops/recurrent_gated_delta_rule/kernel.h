#ifndef INFINI_OPS_ASCEND_RECURRENT_GATED_DELTA_RULE_KERNEL_H_
#define INFINI_OPS_ASCEND_RECURRENT_GATED_DELTA_RULE_KERNEL_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclrtlaunch_qwen4_gdn_prep_bf16.h"
#include "aclrtlaunch_qwen4_prepare_inplace_ssm_bf16.h"
#include "aclrtlaunch_qwen4_state_xfer_f32_bf16.h"
#include "base/recurrent_gated_delta_rule.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "native/ascend/fla_gdn_.h"
#include "native/ascend/gdn_scan_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<RecurrentGatedDeltaRule, Device::Type::kAscend>
    : public RecurrentGatedDeltaRule {
 public:
  Operator(const Tensor q, const Tensor k, const Tensor v, const Tensor g,
           const Tensor beta, Tensor initial_state,
           const std::optional<Tensor> initial_state_indices,
           const std::optional<Tensor> final_state_indices, Tensor out,
           std::optional<Tensor> final_state, bool use_qk_l2norm)
      : RecurrentGatedDeltaRule(q, k, v, g, beta, initial_state,
                                initial_state_indices, final_state_indices, out,
                                final_state, use_qk_l2norm) {
    cap_ = std::max<int64_t>(static_cast<int64_t>(q.shape()[0]), 64);
    std::vector<int32_t> ones(static_cast<size_t>(cap_), 1);
    std::vector<int32_t> arange(static_cast<size_t>(cap_ + 1));
    for (int64_t i = 0; i <= cap_; ++i) {
      arange[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    }
    const size_t bytes = static_cast<size_t>(cap_) * sizeof(int32_t);
    ascend::CheckAcl(
        aclrtMalloc(&ones_i32_dev_, bytes, ACL_MEM_MALLOC_HUGE_FIRST),
        "RecurrentGDN malloc ones");
    ascend::CheckAcl(aclrtMemcpy(ones_i32_dev_, bytes, ones.data(), bytes,
                                 ACL_MEMCPY_HOST_TO_DEVICE),
                     "RecurrentGDN H2D ones");
    ascend::CheckAcl(
        aclrtMalloc(&arange_i32_dev_, bytes + sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST),
        "RecurrentGDN malloc arange");
    ascend::CheckAcl(aclrtMemcpy(arange_i32_dev_, bytes + sizeof(int32_t), arange.data(), bytes + sizeof(int32_t),
                                 ACL_MEMCPY_HOST_TO_DEVICE),
                     "RecurrentGDN H2D arange");
  }

  ~Operator() override {
    if (ascend::IsAclRuntimeAlive()) {
      if (ones_i32_dev_) (void)aclrtFree(ones_i32_dev_);
      if (arange_i32_dev_) (void)aclrtFree(arange_i32_dev_);
    }
    ones_i32_dev_ = nullptr;
    arange_i32_dev_ = nullptr;
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_state,
                  bool use_qk_l2norm) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t B = static_cast<int64_t>(q.shape()[0]);
    const int64_t Hk = static_cast<int64_t>(q.shape()[2]);
    const int64_t Hv = static_cast<int64_t>(v.shape()[2]);
    const int64_t Dk = static_cast<int64_t>(q.shape()[3]);
    const int64_t Dv = static_cast<int64_t>(v.shape()[3]);
    const int64_t pool = static_cast<int64_t>(initial_state.shape()[0]);
    if (B <= 0) return;

    const float q_scale = 1.0f / std::sqrt(static_cast<float>(Dk));

    if (Dk == 128 && Dv == 128 && Hk > 0 && (Hv % Hk == 0) && B <= cap_) {
      const bool use_fla = ascend::qwen4::UseFlaOpApi();
      const char* decode_mode = std::getenv("INFINIOPS_ASCEND_GDN_DECODE_SCAN");
      const bool packed_scan = use_fla && decode_mode && std::string(decode_mode) == "1";
      // FLA overlays register a different recurrent kernel under the
      // same name. Do not dispatch the V1 ABI to that implementation.
      const char* opp = std::getenv("ASCEND_CUSTOM_OPP_PATH");
      const bool scan = !use_fla && opp &&
                        std::string(opp).find("fla_npu") != std::string::npos;
      const aclDataType state_type = use_fla ? ACL_FLOAT : ACL_BF16;
      const aclDataType st_adt = ascend::ToAclDtype(initial_state.dtype());
      const size_t st_elem = ascend::qwen4::ElemBytes(initial_state.dtype());

      const bool inplace_pool = !use_fla && !scan &&
          (initial_state.dtype() == DataType::kBFloat16) &&
          initial_state_indices.has_value() && !final_state.has_value() &&
          (!final_state_indices.has_value() ||
           final_state_indices->data() == initial_state_indices->data());

      const int64_t elems_per_slot = Hv * Dv * Dk;
      const bool cow_inplace_pool = !use_fla && !scan &&
          !inplace_pool && (initial_state.dtype() == DataType::kBFloat16) &&
          initial_state_indices.has_value() && final_state_indices.has_value() &&
          !final_state.has_value() &&
          initial_state.strides()[1] == Dv * Dk &&
          initial_state.strides()[2] == Dk && initial_state.strides()[3] == 1 &&
          (elems_per_slot % 1024 == 0) &&
          (static_cast<int64_t>(initial_state.strides()[0]) >= elems_per_slot) &&
          B <= 512;

      const bool can_fuse_prep = !use_fla && !scan &&
          (q.dtype() == v.dtype()) && (q.dtype() == k.dtype()) &&
          (q.dtype() == DataType::kBFloat16 || q.dtype() == DataType::kFloat32) &&
          q.strides()[3] == 1 && k.strides()[3] == 1 && v.strides()[3] == 1;

      const bool direct_beta =
          (beta.dtype() == DataType::kBFloat16 && beta.IsContiguous());
      const bool fuse_beta_in_prep =
          !direct_beta && can_fuse_prep &&
          (beta.dtype() == DataType::kFloat32 ||
           beta.dtype() == DataType::kBFloat16) &&
          beta.strides()[2] == 1;
      const bool direct_g =
          (g.dtype() == DataType::kFloat32 && g.IsContiguous());
      const bool direct_out =
          (out.dtype() == DataType::kBFloat16 && out.IsContiguous());

      const bool can_fuse_f32_xfer = !use_fla && !scan &&
          !inplace_pool && !cow_inplace_pool && !final_state.has_value() &&
          (initial_state.dtype() == DataType::kFloat32) &&
          initial_state.strides()[1] == Dv * Dk &&
          initial_state.strides()[2] == Dk && initial_state.strides()[3] == 1 &&
          (elems_per_slot % 1024 == 0) &&
          (static_cast<int64_t>(initial_state.strides()[0]) >= elems_per_slot);

      const size_t qk_f32_b =
          can_fuse_prep
              ? 0
              : ascend::qwen4::Align256(static_cast<size_t>(B * Hk * Dk) *
                                        sizeof(float));
      const size_t qk_ss_b =
          can_fuse_prep
              ? 0
              : ascend::qwen4::Align256(static_cast<size_t>(B * Hk) *
                                        sizeof(float));
      const size_t qk_bf16_b =
          ascend::qwen4::Align256(static_cast<size_t>(B * Hk * Dk) * 2u);
      const size_t v_bf16_b =
          ascend::qwen4::Align256(static_cast<size_t>(B * Hv * Dv) * 2u);
      const size_t o_bf16_b = direct_out ? 0 : v_bf16_b;
      const size_t beta_bf16_b =
          direct_beta ? 0
                      : ascend::qwen4::Align256(static_cast<size_t>(B * Hv) * 2u);
      const size_t g_f32_b =
          direct_g ? 0
                   : ascend::qwen4::Align256(static_cast<size_t>(B * Hv) *
                                             sizeof(float));
      const size_t idx_i32_b =
          ascend::qwen4::Align256(static_cast<size_t>(B) * sizeof(int32_t));

      const bool any_inplace_pool = inplace_pool || cow_inplace_pool;
      const size_t st_bf16_b =
          any_inplace_pool
              ? 0
              : ascend::qwen4::Align256(
                    static_cast<size_t>(B * elems_per_slot) * (use_fla ? 4u : 2u));
      const size_t st_raw_b =
          (any_inplace_pool || can_fuse_f32_xfer)
              ? 0
              : ascend::qwen4::Align256(
                    static_cast<size_t>(B * elems_per_slot) * st_elem);

      const size_t total_ws = 2 * qk_f32_b + qk_ss_b + 2 * qk_bf16_b +
                              v_bf16_b + o_bf16_b + beta_bf16_b + g_f32_b +
                              idx_i32_b + st_bf16_b + st_raw_b;

      auto& tmp = ascend::GetWorkspacePool().Ensure(stream, total_ws, "qwen4_tmp");
      auto* ptr = static_cast<uint8_t*>(tmp.buf);
      auto alloc = [&](size_t bytes) -> void* {
        if (bytes == 0) return nullptr;
        void* p = ptr;
        ptr += bytes;
        return p;
      };

      void* tmp_f32_p = alloc(qk_f32_b);
      void* sq_f32_p = alloc(qk_f32_b);
      void* ss_f32_p = alloc(qk_ss_b);
      void* q_bf16_p = alloc(qk_bf16_b);
      void* k_bf16_p = alloc(qk_bf16_b);
      void* v_bf16_p = alloc(v_bf16_b);
      void* o_bf16_p = direct_out ? out.data() : alloc(o_bf16_b);
      void* beta_bf16_p =
          direct_beta ? const_cast<void*>(beta.data()) : alloc(beta_bf16_b);
      void* g_f32_p =
          direct_g ? const_cast<void*>(g.data()) : alloc(g_f32_b);
      void* idx_i32_p = alloc(idx_i32_b);
      void* st_bf16_p = any_inplace_pool ? nullptr : alloc(st_bf16_b);
      void* st_raw_p =
          (any_inplace_pool || can_fuse_f32_xfer) ? nullptr : alloc(st_raw_b);

      const bool need_idx_cast =
          inplace_pool && initial_state_indices.has_value() &&
          !(initial_state_indices->dtype() == DataType::kInt32 &&
            initial_state_indices->IsContiguous()) &&
          B <= 512;

      if (can_fuse_prep) {
        const int64_t total_items = B * (2 * Hk + Hv);
        const uint32_t block_dim =
            static_cast<uint32_t>(std::min<int64_t>(48, total_items));
        const auto ret = aclrtlaunch_qwen4_gdn_prep_bf16(
            block_dim, stream, const_cast<void*>(q.data()),
            const_cast<void*>(k.data()), const_cast<void*>(v.data()),
            need_idx_cast ? const_cast<void*>(initial_state_indices->data())
                          : nullptr,
            fuse_beta_in_prep ? const_cast<void*>(beta.data()) : nullptr,
            q_bf16_p, k_bf16_p, v_bf16_p, need_idx_cast ? idx_i32_p : nullptr,
            fuse_beta_in_prep ? beta_bf16_p : nullptr, B, /*T=*/1, Hk, Hv,
            static_cast<int64_t>(q.strides()[0]),
            static_cast<int64_t>(q.strides()[1]),
            static_cast<int64_t>(q.strides()[2]),
            static_cast<int64_t>(k.strides()[0]),
            static_cast<int64_t>(k.strides()[1]),
            static_cast<int64_t>(k.strides()[2]),
            static_cast<int64_t>(v.strides()[0]),
            static_cast<int64_t>(v.strides()[1]),
            static_cast<int64_t>(v.strides()[2]), use_qk_l2norm ? 1 : 0,
            (q.dtype() == DataType::kFloat32) ? 1 : 0, need_idx_cast ? 1 : 0,
            (need_idx_cast &&
             initial_state_indices->dtype() == DataType::kInt32)
                ? 1
                : 0,
            need_idx_cast
                ? static_cast<int64_t>(initial_state_indices->strides()[0])
                : 1,
            fuse_beta_in_prep ? 1 : 0,
            (beta.dtype() == DataType::kFloat32) ? 1 : 0,
            static_cast<int64_t>(beta.strides()[0]),
            static_cast<int64_t>(beta.strides()[1]));
        ascend::CheckAcl(ret, "qwen4_gdn_prep_bf16 decode execution");
      } else {
        auto prep_qk = [&](const Tensor& src, void* dst_bf16_p) {
          auto t_src = ascend::qwen4::MakeStridedTensor(
              {B, Hk, Dk},
              {static_cast<int64_t>(src.strides()[0]),
               static_cast<int64_t>(src.strides()[2]),
               static_cast<int64_t>(src.strides()[3])},
              ascend::ToAclDtype(src.dtype()), const_cast<void*>(src.data()));
          auto t_dst =
              ascend::qwen4::MakeContigTensor({B, Hk, Dk}, ACL_BF16, dst_bf16_p);
          if (use_qk_l2norm && (!use_fla || packed_scan)) {
            auto t_f32 = ascend::qwen4::MakeContigTensor({B, Hk, Dk}, ACL_FLOAT,
                                                         tmp_f32_p);
            auto t_sq = ascend::qwen4::MakeContigTensor({B, Hk, Dk}, ACL_FLOAT,
                                                        sq_f32_p);
            auto t_ss = ascend::qwen4::MakeContigTensor({B, Hk, 1}, ACL_FLOAT,
                                                        ss_f32_p);
            if (src.dtype() == DataType::kFloat32) {
              ascend::qwen4::RunCopy(t_f32, t_src, stream);
            } else {
              ascend::qwen4::RunCast(t_src, ACL_FLOAT, t_f32, stream);
            }
            ascend::qwen4::RunMul(t_f32, t_f32, t_sq, stream);
            ascend::qwen4::RunReduceSum(t_sq, {2}, true, ACL_FLOAT, t_ss,
                                        stream);
            ascend::qwen4::RunAdds(t_ss, 1e-6f, 1.0f, t_ss, stream);
            ascend::qwen4::RunRsqrt(t_ss, t_ss, stream);
            ascend::qwen4::RunMul(t_f32, t_ss, t_f32, stream);
            ascend::qwen4::RunCast(t_f32, ACL_BF16, t_dst, stream);
          } else if (src.dtype() == DataType::kBFloat16) {
            ascend::qwen4::RunCopy(t_dst, t_src, stream);
          } else {
            ascend::qwen4::RunCast(t_src, ACL_BF16, t_dst, stream);
          }
        };
        prep_qk(q, q_bf16_p);
        prep_qk(k, k_bf16_p);

        auto t_v_in = ascend::qwen4::MakeStridedTensor(
            {B, Hv, Dv},
            {static_cast<int64_t>(v.strides()[0]),
             static_cast<int64_t>(v.strides()[2]),
             static_cast<int64_t>(v.strides()[3])},
            ascend::ToAclDtype(v.dtype()), const_cast<void*>(v.data()));
        auto t_v_bf16 =
            ascend::qwen4::MakeContigTensor({B, Hv, Dv}, ACL_BF16, v_bf16_p);
        if (v.dtype() == DataType::kBFloat16) {
          ascend::qwen4::RunCopy(t_v_bf16, t_v_in, stream);
        } else {
          ascend::qwen4::RunCast(t_v_in, ACL_BF16, t_v_bf16, stream);
        }
      }

      if (!direct_beta && !fuse_beta_in_prep) {
        auto t_b_in = ascend::qwen4::MakeStridedTensor(
            {B, Hv},
            {static_cast<int64_t>(beta.strides()[0]),
             static_cast<int64_t>(beta.strides()[2])},
            ascend::ToAclDtype(beta.dtype()), const_cast<void*>(beta.data()));
        auto t_b_bf16 =
            ascend::qwen4::MakeContigTensor({B, Hv}, ACL_BF16, beta_bf16_p);
        if (beta.dtype() == DataType::kBFloat16) {
          ascend::qwen4::RunCopy(t_b_bf16, t_b_in, stream);
        } else {
          ascend::qwen4::RunCast(t_b_in, ACL_BF16, t_b_bf16, stream);
        }
      }

      if (!direct_g) {
        auto t_g_in = ascend::qwen4::MakeStridedTensor(
            {B, Hv},
            {static_cast<int64_t>(g.strides()[0]),
             static_cast<int64_t>(g.strides()[2])},
            ascend::ToAclDtype(g.dtype()), const_cast<void*>(g.data()));
        auto t_g_f32 =
            ascend::qwen4::MakeContigTensor({B, Hv}, ACL_FLOAT, g_f32_p);
        if (g.dtype() == DataType::kFloat32) {
          ascend::qwen4::RunCopy(t_g_f32, t_g_in, stream);
        } else {
          ascend::qwen4::RunCast(t_g_in, ACL_FLOAT, t_g_f32, stream);
        }
      }

      auto t_q = ascend::qwen4::MakeContigTensor({B, Hk, Dk}, ACL_BF16, q_bf16_p);
      auto t_k = ascend::qwen4::MakeContigTensor({B, Hk, Dk}, ACL_BF16, k_bf16_p);
      auto t_v = ascend::qwen4::MakeContigTensor({B, Hv, Dv}, ACL_BF16, v_bf16_p);
      auto t_b =
          ascend::qwen4::MakeContigTensor({B, Hv}, ACL_BF16, beta_bf16_p);
      auto t_g = ascend::qwen4::MakeContigTensor({B, Hv}, ACL_FLOAT, g_f32_p);
      auto t_seqlens =
          ascend::qwen4::MakeContigTensor({B}, ACL_INT32, ones_i32_dev_);
      auto t_o = ascend::qwen4::MakeContigTensor({B, Hv, Dv}, ACL_BF16, o_bf16_p);

      // CANN recurrent GDN is unavailable for this Qwen4 decode shape on some
      // Ascend releases. Reuse the fully prepared q/k/v/beta/g tensors above
      // for the CPU reference fallback so q/k normalization and dtype/layout
      // conversion remain identical to the native path.
      const bool use_fla_recurrent_fallback = !use_fla &&
          ascend::qwen4::GetFlaRecurrentGatedDeltaRule() != nullptr &&
          initial_state_indices.has_value() &&
          initial_state_indices->dtype() == DataType::kInt32 &&
          g.dtype() == DataType::kFloat32;
      if (use_fla_recurrent_fallback) {
        ascend::qwen4::RunFlaRecurrentGatedDeltaRule(
            q_bf16_p, k_bf16_p, v_bf16_p, beta_bf16_p, initial_state.data(),
            const_cast<void *>(initial_state_indices->data()),
            const_cast<void *>(final_state_indices.has_value()
                                   ? final_state_indices->data()
                                   : initial_state_indices->data()),
            g_f32_p, o_bf16_p,
            pool, B, Hk, Hv, Dk, Dv, q_scale, stream);
        return;
      }

      auto t_pool = ascend::qwen4::MakeStridedTensor(
          {pool, Hv, Dv, Dk},
          {static_cast<int64_t>(initial_state.strides()[0]),
           static_cast<int64_t>(initial_state.strides()[1]),
           static_cast<int64_t>(initial_state.strides()[2]),
           static_cast<int64_t>(initial_state.strides()[3])},
          st_adt, initial_state.data());

      if (inplace_pool) {
        if (initial_state_indices->dtype() == DataType::kInt32 &&
            initial_state_indices->IsContiguous()) {
          auto t_idx_in = ascend::qwen4::MakeContigTensor(
              {B}, ACL_INT32,
              const_cast<void*>(initial_state_indices->data()));
          ascend::qwen4::RunRecurrentGatedDeltaRule(t_q, t_k, t_v, t_b, t_pool,
                                                    t_seqlens, t_idx_in, t_g,
                                                    q_scale, t_o, stream);
        } else if (can_fuse_prep && need_idx_cast) {
          auto t_idx32 =
              ascend::qwen4::MakeContigTensor({B}, ACL_INT32, idx_i32_p);
          ascend::qwen4::RunRecurrentGatedDeltaRule(t_q, t_k, t_v, t_b, t_pool,
                                                    t_seqlens, t_idx32, t_g,
                                                    q_scale, t_o, stream);
        } else {
          auto t_idx_in = ascend::qwen4::MakeStridedTensor(
              {B}, {static_cast<int64_t>(initial_state_indices->strides()[0])},
              ascend::ToAclDtype(initial_state_indices->dtype()),
              const_cast<void*>(initial_state_indices->data()));
          auto t_idx32 =
              ascend::qwen4::MakeContigTensor({B}, ACL_INT32, idx_i32_p);
          ascend::qwen4::RunCast(t_idx_in, ACL_INT32, t_idx32, stream);
          ascend::qwen4::RunRecurrentGatedDeltaRule(t_q, t_k, t_v, t_b, t_pool,
                                                    t_seqlens, t_idx32, t_g,
                                                    q_scale, t_o, stream);
        }
      } else if (cow_inplace_pool) {
        const bool final_is_contig_i32 =
            (final_state_indices->dtype() == DataType::kInt32 &&
             final_state_indices->IsContiguous());
        const uint32_t cow_blocks = static_cast<uint32_t>(
            std::min<int64_t>(48, std::max<int64_t>(1, elems_per_slot / 1024)));
        const auto ret = aclrtlaunch_qwen4_prepare_inplace_ssm_bf16(
            cow_blocks, stream, initial_state.data(),
            const_cast<void*>(initial_state_indices->data()),
            const_cast<void*>(final_state_indices->data()),
            final_is_contig_i32 ? nullptr : idx_i32_p, B, pool, elems_per_slot,
            static_cast<int64_t>(initial_state.strides()[0]),
            (initial_state_indices->dtype() == DataType::kInt32) ? 1 : 0,
            static_cast<int64_t>(initial_state_indices->strides()[0]),
            (final_state_indices->dtype() == DataType::kInt32) ? 1 : 0,
            static_cast<int64_t>(final_state_indices->strides()[0]),
            final_is_contig_i32 ? 0 : 1);
        ascend::CheckAcl(ret, "qwen4_prepare_inplace_ssm_bf16 execution");

        auto t_idx_use = ascend::qwen4::MakeContigTensor(
            {B}, ACL_INT32,
            final_is_contig_i32
                ? const_cast<void*>(final_state_indices->data())
                : idx_i32_p);
        ascend::qwen4::RunRecurrentGatedDeltaRule(t_q, t_k, t_v, t_b, t_pool,
                                                  t_seqlens, t_idx_use, t_g,
                                                  q_scale, t_o, stream);
      } else if (can_fuse_f32_xfer) {
        const int64_t total_chunks = B * (elems_per_slot / 1024);
        const uint32_t xfer_blocks =
            static_cast<uint32_t>(std::min<int64_t>(48, total_chunks));
        const int64_t pool_s0 =
            static_cast<int64_t>(initial_state.strides()[0]);

        // 1. Fused gather + FP32->BF16 cast
        {
          const bool has_ridx = initial_state_indices.has_value();
          const auto ret = aclrtlaunch_qwen4_state_xfer_f32_bf16(
              xfer_blocks, stream, initial_state.data(), st_bf16_p,
              has_ridx ? const_cast<void*>(initial_state_indices->data())
                       : nullptr,
              B, pool, elems_per_slot, pool_s0, has_ridx ? 1 : 0,
              (has_ridx && initial_state_indices->dtype() == DataType::kInt32)
                  ? 1
                  : 0,
              has_ridx
                  ? static_cast<int64_t>(initial_state_indices->strides()[0])
                  : 1,
              /*is_scatter=*/0);
          ascend::CheckAcl(ret, "qwen4_state_xfer_f32_bf16 gather");
        }

        auto t_st_bf16 = ascend::qwen4::MakeContigTensor(
            {B, Hv, Dv, Dk}, ACL_BF16, st_bf16_p);
        auto t_arange = ascend::qwen4::MakeContigTensor({B}, ACL_INT32,
                                                        arange_i32_dev_);
        ascend::qwen4::RunRecurrentGatedDeltaRule(t_q, t_k, t_v, t_b, t_st_bf16,
                                                  t_seqlens, t_arange, t_g,
                                                  q_scale, t_o, stream);

        // 2. Fused BF16->FP32 cast + scatter
        {
          const auto& widx_opt = final_state_indices.has_value()
                                     ? final_state_indices
                                     : initial_state_indices;
          const bool has_widx = widx_opt.has_value();
          const auto ret = aclrtlaunch_qwen4_state_xfer_f32_bf16(
              xfer_blocks, stream, initial_state.data(), st_bf16_p,
              has_widx ? const_cast<void*>(widx_opt->data()) : nullptr, B, pool,
              elems_per_slot, pool_s0, has_widx ? 1 : 0,
              (has_widx && widx_opt->dtype() == DataType::kInt32) ? 1 : 0,
              has_widx ? static_cast<int64_t>(widx_opt->strides()[0]) : 1,
              /*is_scatter=*/1);
          ascend::CheckAcl(ret, "qwen4_state_xfer_f32_bf16 scatter");
        }
      } else {
        auto t_st_bf16 = ascend::qwen4::MakeContigTensor(
            {B, Hv, Dv, Dk}, state_type, st_bf16_p);
        if (initial_state_indices.has_value()) {
          auto t_idx = ascend::qwen4::MakeStridedTensor(
              {B}, {static_cast<int64_t>(initial_state_indices->strides()[0])},
              ascend::ToAclDtype(initial_state_indices->dtype()),
              const_cast<void*>(initial_state_indices->data()));
          if (st_adt == state_type) {
            ascend::qwen4::RunIndexSelect(t_pool, 0, t_idx, t_st_bf16, stream);
          } else {
            auto t_st_raw = ascend::qwen4::MakeContigTensor(
                {B, Hv, Dv, Dk}, st_adt, st_raw_p);
            ascend::qwen4::RunIndexSelect(t_pool, 0, t_idx, t_st_raw, stream);
            ascend::qwen4::RunCast(t_st_raw, state_type, t_st_bf16, stream);
          }
        } else {
          auto t_st_slice = ascend::qwen4::MakeStridedTensor(
              {B, Hv, Dv, Dk},
              {static_cast<int64_t>(initial_state.strides()[0]),
               static_cast<int64_t>(initial_state.strides()[1]),
               static_cast<int64_t>(initial_state.strides()[2]),
               static_cast<int64_t>(initial_state.strides()[3])},
              st_adt, initial_state.data());
          if (st_adt == state_type) {
            ascend::qwen4::RunCopy(t_st_bf16, t_st_slice, stream);
          } else {
            ascend::qwen4::RunCast(t_st_slice, state_type, t_st_bf16, stream);
          }
        }

        auto t_arange = ascend::qwen4::MakeContigTensor({B}, ACL_INT32,
                                                        arange_i32_dev_);
        if (packed_scan) {
          // Flatten independent batch rows into the head dimension. Each
          // head consumes exactly one token and owns a distinct state slice.
          ascend::qwen4::RunGdnScan(
              q_bf16_p, k_bf16_p, v_bf16_p, g_f32_p, beta_bf16_p,
              st_bf16_p, st_bf16_p, o_bf16_p, {1},
              B * Hk, B * Hv, Dk, Dv, q_scale, stream, true);
        } else if (use_fla) {
          using namespace ascend::qwen4;
          auto cu = MakeContigTensor({B + 1}, ACL_INT32, arange_i32_dev_);
          static auto prepare = FlaSymbol<RecurrentGatedDeltaRuleV2Ws>(
              "aclnnRecurrentGatedDeltaRuleV2GetWorkspaceSize");
          static auto launch = FlaSymbol<FlaLaunch>("aclnnRecurrentGatedDeltaRuleV2");
          uint64_t ws = 0;
          aclOpExecutor* exec = nullptr;
          ascend::CheckAcl(prepare(
              t_q, t_k, t_v, t_b, t_st_bf16, cu, t_arange, t_g,
              nullptr, nullptr, nullptr, nullptr, q_scale, use_qk_l2norm,
              false, false, false, t_o, &ws, &exec), "FLA recurrent GDN prepare");
          RunFlaOp("FLA recurrent GDN", launch, ws, exec, stream);
        } else if (scan) {
          ascend::qwen4::RunGdnScan(
              q_bf16_p, k_bf16_p, v_bf16_p, g_f32_p, beta_bf16_p,
              st_bf16_p, st_bf16_p, o_bf16_p, std::vector<int32_t>(B, 1),
              Hk, Hv, Dk, Dv, q_scale, stream);
        } else {
          ascend::qwen4::RunRecurrentGatedDeltaRule(
              t_q, t_k, t_v, t_b, t_st_bf16, t_seqlens, t_arange, t_g,
              q_scale, t_o, stream);
        }

        auto t_st_out = ascend::qwen4::MakeContigTensor(
            {B, Hv, Dv, Dk}, st_adt,
            st_adt == state_type ? st_bf16_p
                                                         : st_raw_p);
        if (st_adt != state_type) {
          ascend::qwen4::RunCast(t_st_bf16, st_adt, t_st_out, stream);
        }

        auto write_pool = [&](const Tensor& idx_t) {
          auto t_widx = ascend::qwen4::MakeStridedTensor(
              {B}, {static_cast<int64_t>(idx_t.strides()[0])},
              ascend::ToAclDtype(idx_t.dtype()),
              const_cast<void*>(idx_t.data()));
          ascend::qwen4::RunInplaceIndexCopy(t_pool, 0, t_widx, t_st_out,
                                             stream);
        };

        if (final_state_indices.has_value()) {
          write_pool(*final_state_indices);
        } else if (final_state.has_value()) {
          auto t_fst = ascend::qwen4::MakeStridedTensor(
              {B, Hv, Dv, Dk},
              {static_cast<int64_t>(final_state->strides()[0]),
               static_cast<int64_t>(final_state->strides()[1]),
               static_cast<int64_t>(final_state->strides()[2]),
               static_cast<int64_t>(final_state->strides()[3])},
              ascend::ToAclDtype(final_state->dtype()), final_state->data());
          if (final_state->dtype() == initial_state.dtype()) {
            ascend::qwen4::RunCopy(t_fst, t_st_out, stream);
          } else {
            ascend::qwen4::RunCast(t_st_bf16,
                                   ascend::ToAclDtype(final_state->dtype()),
                                   t_fst, stream);
          }
        } else if (initial_state_indices.has_value()) {
          write_pool(*initial_state_indices);
        } else {
          auto t_st_slice = ascend::qwen4::MakeStridedTensor(
              {B, Hv, Dv, Dk},
              {static_cast<int64_t>(initial_state.strides()[0]),
               static_cast<int64_t>(initial_state.strides()[1]),
               static_cast<int64_t>(initial_state.strides()[2]),
               static_cast<int64_t>(initial_state.strides()[3])},
              st_adt, initial_state.data());
          ascend::qwen4::RunCopy(t_st_slice, t_st_out, stream);
        }
      }

      if (!direct_out) {
        auto t_o_src =
            ascend::qwen4::MakeContigTensor({B, 1, Hv, Dv}, ACL_BF16, o_bf16_p);
        auto t_o_dst = ascend::qwen4::MakeStridedTensor(
            {B, 1, Hv, Dv},
            {static_cast<int64_t>(out.strides()[0]),
             static_cast<int64_t>(out.strides()[1]),
             static_cast<int64_t>(out.strides()[2]),
             static_cast<int64_t>(out.strides()[3])},
            ascend::ToAclDtype(out.dtype()), out.data());
        if (out.dtype() == DataType::kBFloat16) {
          ascend::qwen4::RunCopy(t_o_dst, t_o_src, stream);
        } else {
          ascend::qwen4::RunCast(t_o_src, ascend::ToAclDtype(out.dtype()),
                                 t_o_dst, stream);
        }
      }
      return;
    }

    throw std::runtime_error("RecurrentGatedDeltaRule Ascend: unsupported Dk/Dv/B");
  }

 private:
  int64_t cap_{64};
  void* ones_i32_dev_{nullptr};
  void* arange_i32_dev_{nullptr};
};

}  // namespace infini::ops

#endif
