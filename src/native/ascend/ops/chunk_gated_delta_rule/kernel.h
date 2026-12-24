#ifndef INFINI_OPS_ASCEND_CHUNK_GATED_DELTA_RULE_KERNEL_H_
#define INFINI_OPS_ASCEND_CHUNK_GATED_DELTA_RULE_KERNEL_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclrtlaunch_qwen4_b3_scan.h"
#include "aclrtlaunch_qwen4_gdn_prep_bf16.h"
#include "aclrtlaunch_qwen4_state_xfer_f32_bf16.h"
#include "base/chunk_gated_delta_rule.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "native/ascend/fla_gdn_.h"
#include "native/ascend/gdn_scan_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<ChunkGatedDeltaRule, Device::Type::kAscend>
    : public ChunkGatedDeltaRule {
 public:
  Operator(const Tensor q, const Tensor k, const Tensor v, const Tensor g,
           const Tensor beta, Tensor initial_state,
           const std::optional<Tensor> cu_seqlens,
           const std::optional<Tensor> initial_state_indices,
           const std::optional<Tensor> final_state_indices, Tensor out,
           std::optional<Tensor> final_state, bool use_qk_l2norm,
           size_t chunk_size)
      : ChunkGatedDeltaRule(q, k, v, g, beta, initial_state, cu_seqlens,
                            initial_state_indices, final_state_indices, out,
                            final_state, use_qk_l2norm, chunk_size) {}

  bool capture_safe() const override { return false; }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_state, bool use_qk_l2norm,
                  size_t chunk_size) const override {
    (void)chunk_size;
    auto stream = static_cast<aclrtStream>(stream_);

    const int64_t B = static_cast<int64_t>(q.shape()[0]);
    const int64_t T = static_cast<int64_t>(q.shape()[1]);
    const int64_t Hk = static_cast<int64_t>(q.shape()[2]);
    const int64_t Hv = static_cast<int64_t>(v.shape()[2]);
    const int64_t Dk = static_cast<int64_t>(q.shape()[3]);
    const int64_t Dv = static_cast<int64_t>(v.shape()[3]);
    const int64_t pool = static_cast<int64_t>(initial_state.shape()[0]);
    const int64_t num_reqs = cu_seqlens.has_value()
                                 ? static_cast<int64_t>(cu_seqlens->numel() - 1)
                                 : B;
    if (num_reqs <= 0 || B <= 0 || T <= 0) return;

    const float q_scale = 1.0f / std::sqrt(static_cast<float>(Dk));

    // Fast pure-NPU path using CANN 9.1.0 aclnnChunkGatedDeltaRule.
    if (Dk == 128 && Dv == 128 && Hk > 0 && (Hv % Hk == 0)) {
      std::vector<int32_t> seq_lens_h(static_cast<size_t>(num_reqs), 0);
      int64_t total_tokens = 0;
      if (cu_seqlens.has_value()) {
        auto cu_h = ascend::qwen4::ReadIndices(*cu_seqlens, stream);
        for (int64_t r = 0; r < num_reqs; ++r) {
          int64_t len = cu_h[static_cast<size_t>(r + 1)] - cu_h[static_cast<size_t>(r)];
          seq_lens_h[static_cast<size_t>(r)] = static_cast<int32_t>(len);
          total_tokens += len;
        }
      } else {
        for (int64_t r = 0; r < num_reqs; ++r) {
          seq_lens_h[static_cast<size_t>(r)] = static_cast<int32_t>(T);
        }
        total_tokens = B * T;
      }
      if (total_tokens <= 0) return;

      const bool use_fla = ascend::qwen4::UseFlaOpApi();
      const aclDataType state_type = use_fla ? ACL_FLOAT : ACL_BF16;
      const aclDataType st_adt = ascend::ToAclDtype(initial_state.dtype());
      const size_t st_elem = ascend::qwen4::ElemBytes(initial_state.dtype());

      const bool can_fuse_prep =
          false && (total_tokens == B * T) && (q.dtype() == k.dtype()) &&
          (q.dtype() == v.dtype()) &&
          (q.dtype() == DataType::kBFloat16 || q.dtype() == DataType::kFloat32) &&
          q.strides()[3] == 1 && k.strides()[3] == 1 && v.strides()[3] == 1;
      const bool direct_beta =
          (total_tokens == B * T) && beta.dtype() == DataType::kBFloat16 &&
          beta.IsContiguous();
      const bool fuse_beta_in_prep =
          !direct_beta && can_fuse_prep &&
          (beta.dtype() == DataType::kFloat32 ||
           beta.dtype() == DataType::kBFloat16) &&
          beta.strides()[2] == 1;
      const bool direct_g =
          (total_tokens == B * T) && g.dtype() == DataType::kFloat32 &&
          g.IsContiguous();
      const bool direct_out =
          out.dtype() == DataType::kBFloat16 && out.IsContiguous() &&
          static_cast<int64_t>(out.numel()) == total_tokens * Hv * Dv;

      const size_t qk_f32_b =
          can_fuse_prep
              ? 0
              : ascend::qwen4::Align256(static_cast<size_t>(B * T * Hk * Dk) *
                                        sizeof(float));
      const size_t qk_ss_b =
          can_fuse_prep
              ? 0
              : ascend::qwen4::Align256(static_cast<size_t>(B * T * Hk) *
                                        sizeof(float));
      const size_t qk_bf16_b = ascend::qwen4::Align256(static_cast<size_t>(B * T * Hk * Dk) * 2u);
      const size_t v_bf16_b = ascend::qwen4::Align256(static_cast<size_t>(B * T * Hv * Dv) * 2u);
      const size_t o_bf16_b = direct_out ? 0 : v_bf16_b;
      const size_t beta_bf16_b =
          direct_beta ? 0 : ascend::qwen4::Align256(static_cast<size_t>(B * T * Hv) * 2u);
      const size_t g_f32_b =
          direct_g ? 0 : ascend::qwen4::Align256(static_cast<size_t>(B * T * Hv) * sizeof(float));
      const size_t st_bf16_b = ascend::qwen4::Align256(static_cast<size_t>(num_reqs * Hv * Dv * Dk) * (use_fla ? 4u : 2u));
      const size_t st_raw_b = ascend::qwen4::Align256(static_cast<size_t>(num_reqs * Hv * Dv * Dk) * st_elem);

      const size_t total_ws =
          2 * qk_f32_b + qk_ss_b + 2 * qk_bf16_b + v_bf16_b + o_bf16_b +
          beta_bf16_b + g_f32_b + 2 * st_bf16_b + st_raw_b;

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
      void* beta_bf16_p = direct_beta ? const_cast<void*>(beta.data()) : alloc(beta_bf16_b);
      void* g_f32_p = direct_g ? const_cast<void*>(g.data()) : alloc(g_f32_b);
      void* init_st_bf16_p = alloc(st_bf16_b);
      void* final_st_bf16_p = alloc(st_bf16_b);
      void* st_raw_p = alloc(st_raw_b);

      if (can_fuse_prep) {
        const int64_t total_items = B * T * (2 * Hk + Hv);
        const uint32_t block_dim =
            static_cast<uint32_t>(std::min<int64_t>(48, total_items));
        const auto ret = aclrtlaunch_qwen4_gdn_prep_bf16(
            block_dim, stream, const_cast<void*>(q.data()),
            const_cast<void*>(k.data()), const_cast<void*>(v.data()), nullptr,
            fuse_beta_in_prep ? const_cast<void*>(beta.data()) : nullptr,
            q_bf16_p, k_bf16_p, v_bf16_p, nullptr,
            fuse_beta_in_prep ? beta_bf16_p : nullptr, B, T, Hk, Hv,
            static_cast<int64_t>(q.strides()[0]),
            static_cast<int64_t>(q.strides()[1]),
            static_cast<int64_t>(q.strides()[2]),
            static_cast<int64_t>(k.strides()[0]),
            static_cast<int64_t>(k.strides()[1]),
            static_cast<int64_t>(k.strides()[2]),
            static_cast<int64_t>(v.strides()[0]),
            static_cast<int64_t>(v.strides()[1]),
            static_cast<int64_t>(v.strides()[2]), use_qk_l2norm ? 1 : 0,
            (q.dtype() == DataType::kFloat32) ? 1 : 0, 0, 0, 1,
            fuse_beta_in_prep ? 1 : 0,
            (beta.dtype() == DataType::kFloat32) ? 1 : 0,
            static_cast<int64_t>(beta.strides()[0]),
            static_cast<int64_t>(beta.strides()[1]));
        ascend::CheckAcl(ret, "qwen4_gdn_prep_bf16 prefill execution");
      } else {
        auto prep_qk = [&](const Tensor& src, void* dst_bf16_p) {
          auto t_src = ascend::qwen4::MakeStridedTensor(
              {B, T, Hk, Dk},
              {static_cast<int64_t>(src.strides()[0]),
               static_cast<int64_t>(src.strides()[1]),
               static_cast<int64_t>(src.strides()[2]),
               static_cast<int64_t>(src.strides()[3])},
              ascend::ToAclDtype(src.dtype()), const_cast<void*>(src.data()));
          auto t_dst = ascend::qwen4::MakeContigTensor({B, T, Hk, Dk}, ACL_BF16, dst_bf16_p);
          if (use_qk_l2norm && !use_fla) {
            auto t_f32 = ascend::qwen4::MakeContigTensor({B, T, Hk, Dk}, ACL_FLOAT, tmp_f32_p);
            auto t_sq = ascend::qwen4::MakeContigTensor({B, T, Hk, Dk}, ACL_FLOAT, sq_f32_p);
            auto t_ss = ascend::qwen4::MakeContigTensor({B, T, Hk, 1}, ACL_FLOAT, ss_f32_p);
            if (src.dtype() == DataType::kFloat32) {
              ascend::qwen4::RunCopy(t_f32, t_src, stream);
            } else {
              ascend::qwen4::RunCast(t_src, ACL_FLOAT, t_f32, stream);
            }
            ascend::qwen4::RunMul(t_f32, t_f32, t_sq, stream);
            ascend::qwen4::RunReduceSum(t_sq, {3}, true, ACL_FLOAT, t_ss, stream);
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
            {B, T, Hv, Dv},
            {static_cast<int64_t>(v.strides()[0]),
             static_cast<int64_t>(v.strides()[1]),
             static_cast<int64_t>(v.strides()[2]),
             static_cast<int64_t>(v.strides()[3])},
            ascend::ToAclDtype(v.dtype()), const_cast<void*>(v.data()));
        auto t_v_bf16 = ascend::qwen4::MakeContigTensor({B, T, Hv, Dv}, ACL_BF16, v_bf16_p);
        if (v.dtype() == DataType::kBFloat16) {
          ascend::qwen4::RunCopy(t_v_bf16, t_v_in, stream);
        } else {
          ascend::qwen4::RunCast(t_v_in, ACL_BF16, t_v_bf16, stream);
        }
      }

      if (!direct_beta && !fuse_beta_in_prep) {
        auto t_b_in = ascend::qwen4::MakeStridedTensor(
            {B, T, Hv},
            {static_cast<int64_t>(beta.strides()[0]),
             static_cast<int64_t>(beta.strides()[1]),
             static_cast<int64_t>(beta.strides()[2])},
            ascend::ToAclDtype(beta.dtype()), const_cast<void*>(beta.data()));
        auto t_b_bf16 = ascend::qwen4::MakeContigTensor({B, T, Hv}, ACL_BF16, beta_bf16_p);
        if (beta.dtype() == DataType::kBFloat16) {
          ascend::qwen4::RunCopy(t_b_bf16, t_b_in, stream);
        } else {
          ascend::qwen4::RunCast(t_b_in, ACL_BF16, t_b_bf16, stream);
        }
      }

      if (!direct_g) {
        auto t_g_in = ascend::qwen4::MakeStridedTensor(
            {B, T, Hv},
            {static_cast<int64_t>(g.strides()[0]),
             static_cast<int64_t>(g.strides()[1]),
             static_cast<int64_t>(g.strides()[2])},
            ascend::ToAclDtype(g.dtype()), const_cast<void*>(g.data()));
        auto t_g_f32 = ascend::qwen4::MakeContigTensor({B, T, Hv}, ACL_FLOAT, g_f32_p);
        if (g.dtype() == DataType::kFloat32) {
          ascend::qwen4::RunCopy(t_g_f32, t_g_in, stream);
        } else {
          ascend::qwen4::RunCast(t_g_in, ACL_FLOAT, t_g_f32, stream);
        }
      }

      // Gather initial_state [num_reqs, Hv, Dv, Dk] -> BF16
      auto t_pool = ascend::qwen4::MakeStridedTensor(
          {pool, Hv, Dv, Dk},
          {static_cast<int64_t>(initial_state.strides()[0]),
           static_cast<int64_t>(initial_state.strides()[1]),
           static_cast<int64_t>(initial_state.strides()[2]),
           static_cast<int64_t>(initial_state.strides()[3])},
          st_adt, initial_state.data());
      auto t_init_st_bf16 = ascend::qwen4::MakeContigTensor(
          {num_reqs, Hv, Dv, Dk}, state_type, init_st_bf16_p);
      if (initial_state_indices.has_value()) {
        auto t_idx = ascend::qwen4::MakeStridedTensor(
            {num_reqs}, {static_cast<int64_t>(initial_state_indices->strides()[0])},
            ascend::ToAclDtype(initial_state_indices->dtype()),
            const_cast<void*>(initial_state_indices->data()));
        if (st_adt == state_type) {
          ascend::qwen4::RunIndexSelect(t_pool, 0, t_idx, t_init_st_bf16, stream);
        } else {
          auto t_st_raw = ascend::qwen4::MakeContigTensor(
              {num_reqs, Hv, Dv, Dk}, st_adt, st_raw_p);
          ascend::qwen4::RunIndexSelect(t_pool, 0, t_idx, t_st_raw, stream);
          ascend::qwen4::RunCast(t_st_raw, state_type, t_init_st_bf16, stream);
        }
      } else {
        auto t_st_slice = ascend::qwen4::MakeStridedTensor(
            {num_reqs, Hv, Dv, Dk},
            {static_cast<int64_t>(initial_state.strides()[0]),
             static_cast<int64_t>(initial_state.strides()[1]),
             static_cast<int64_t>(initial_state.strides()[2]),
             static_cast<int64_t>(initial_state.strides()[3])},
            st_adt, initial_state.data());
        if (st_adt == state_type) {
          ascend::qwen4::RunCopy(t_init_st_bf16, t_st_slice, stream);
        } else {
          ascend::qwen4::RunCast(t_st_slice, state_type, t_init_st_bf16, stream);
        }
      }

      auto t_final_st_bf16 = ascend::qwen4::MakeContigTensor(
          {num_reqs, Hv, Dv, Dk}, state_type, final_st_bf16_p);

      if (use_fla) {
        using namespace ascend::qwen4;
        static auto prepare = FlaSymbol<ChunkGatedDeltaRuleFwdWs>(
            "aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize");
        static auto launch = FlaSymbol<FlaLaunch>("aclnnChunkGatedDeltaRuleFwd");
        std::vector<int64_t> offsets{0}, chunks;
        constexpr int64_t tile = 64;
        for (int64_t r = 0; r < num_reqs; ++r) {
          offsets.push_back(offsets.back() + seq_lens_h[r]);
          for (int64_t j = 0; j * tile < seq_lens_h[r]; ++j) {
            chunks.push_back(r);
            chunks.push_back(j);
          }
        }
        AclIntArrayGuard cu(aclCreateIntArray(offsets.data(), offsets.size()));
        AclIntArrayGuard ci(aclCreateIntArray(chunks.data(), chunks.size()));
        auto fq = MakeContigTensor({1, total_tokens, Hk, Dk}, ACL_BF16, q_bf16_p);
        auto fk = MakeContigTensor({1, total_tokens, Hk, Dk}, ACL_BF16, k_bf16_p);
        auto fv = MakeContigTensor({1, total_tokens, Hv, Dv}, ACL_BF16, v_bf16_p);
        auto fg = MakeContigTensor({1, total_tokens, Hv}, ACL_FLOAT, g_f32_p);
        auto fb = MakeContigTensor({1, total_tokens, Hv}, ACL_BF16, beta_bf16_p);
        auto fo = MakeContigTensor({1, total_tokens, Hv, Dv}, ACL_BF16, o_bf16_p);
        uint64_t ws = 0;
        aclOpExecutor* exec = nullptr;
        ascend::CheckAcl(prepare(
            fq, fk, fv, fg, fb, nullptr, nullptr, t_init_st_bf16, cu, ci,
            "BSND", q_scale, tile, false, use_qk_l2norm, false, true, fo,
            t_final_st_bf16, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, &ws, &exec), "FLA chunk GDN prepare");
        RunFlaOp("FLA chunk GDN", launch, ws, exec, stream);
      } else if (std::getenv("INFINILM_FLA_RAW") != nullptr &&
          beta.dtype() == DataType::kFloat32 && g.dtype() == DataType::kFloat32) {
        ascend::qwen4::RunFlaChunkRaw(
            const_cast<void*>(q.data()), const_cast<void*>(k.data()),
            const_cast<void*>(v.data()), const_cast<void*>(g.data()),
            const_cast<void*>(beta.data()), init_st_bf16_p, o_bf16_p,
            final_st_bf16_p, seq_lens_h.data(), num_reqs, total_tokens,
            Hk, Dk, Hv, Dv, q_scale, stream);
      } else if (std::getenv("INFINILM_FLA_BRIDGE") != nullptr) {
        ascend::qwen4::RunFlaChunkGatedDeltaRule(
            q_bf16_p, k_bf16_p, v_bf16_p, g_f32_p, beta_bf16_p,
            init_st_bf16_p, o_bf16_p, final_st_bf16_p, seq_lens_h.data(),
            num_reqs, total_tokens, Hk, Dk, Hv, Dv, q_scale, stream);
      } else if (Hk == 4 && Hv == 8 && Dk == 128 && Dv == 128 &&
                 std::getenv("INFINIOPS_QWEN4_B3_SCAN") &&
                 std::string(std::getenv("INFINIOPS_QWEN4_B3_SCAN")) == "1") {
        int64_t start = 0;
        for (int64_t r = 0; r < num_reqs; ++r) {
          ascend::CheckAcl(aclrtlaunch_qwen4_b3_scan(
              32, stream, q_bf16_p, k_bf16_p, v_bf16_p, g_f32_p, beta_bf16_p,
              init_st_bf16_p, final_st_bf16_p, o_bf16_p, start, seq_lens_h[r],
              r, q_scale), "Qwen4 910B3 scan");
          start += seq_lens_h[r];
        }
      } else {
        ascend::qwen4::RunGdnScan(
            q_bf16_p, k_bf16_p, v_bf16_p, g_f32_p, beta_bf16_p,
            init_st_bf16_p, final_st_bf16_p, o_bf16_p, seq_lens_h,
            Hk, Hv, Dk, Dv, q_scale, stream);
      }

      // Copy/cast out [B, T, Hv, Dv] (or [1, total_tokens, Hv, Dv])
      if (!direct_out) {
        const int64_t out_b = cu_seqlens.has_value() ? 1 : B;
        const int64_t out_t = cu_seqlens.has_value() ? total_tokens : T;
        auto t_o_src = ascend::qwen4::MakeContigTensor({out_b, out_t, Hv, Dv}, ACL_BF16, o_bf16_p);
        auto t_o_dst = ascend::qwen4::MakeStridedTensor(
            {out_b, out_t, Hv, Dv},
            {static_cast<int64_t>(out.strides()[0]),
             static_cast<int64_t>(out.strides()[1]),
             static_cast<int64_t>(out.strides()[2]),
             static_cast<int64_t>(out.strides()[3])},
            ascend::ToAclDtype(out.dtype()), out.data());
        if (out.dtype() == DataType::kBFloat16) {
          ascend::qwen4::RunCopy(t_o_dst, t_o_src, stream);
        } else {
          ascend::qwen4::RunCast(t_o_src, ascend::ToAclDtype(out.dtype()), t_o_dst, stream);
        }
      }

      // Scatter/copy final_state back to pool or final_state tensor
      auto t_st_out = ascend::qwen4::MakeContigTensor(
          {num_reqs, Hv, Dv, Dk}, st_adt,
          st_adt == state_type ? final_st_bf16_p : st_raw_p);
      if (st_adt != state_type) {
        ascend::qwen4::RunCast(t_final_st_bf16, st_adt, t_st_out, stream);
      }

      auto write_pool = [&](const Tensor& idx_t) {
        auto t_widx = ascend::qwen4::MakeStridedTensor(
            {num_reqs}, {static_cast<int64_t>(idx_t.strides()[0])},
            ascend::ToAclDtype(idx_t.dtype()), const_cast<void*>(idx_t.data()));
        ascend::qwen4::RunInplaceIndexCopy(t_pool, 0, t_widx, t_st_out, stream);
      };

      if (final_state_indices.has_value()) {
        write_pool(*final_state_indices);
      } else if (final_state.has_value()) {
        auto t_fst = ascend::qwen4::MakeStridedTensor(
            {num_reqs, Hv, Dv, Dk},
            {static_cast<int64_t>(final_state->strides()[0]),
             static_cast<int64_t>(final_state->strides()[1]),
             static_cast<int64_t>(final_state->strides()[2]),
             static_cast<int64_t>(final_state->strides()[3])},
            ascend::ToAclDtype(final_state->dtype()), final_state->data());
        if (final_state->dtype() == initial_state.dtype()) {
          ascend::qwen4::RunCopy(t_fst, t_st_out, stream);
        } else {
          ascend::qwen4::RunCast(t_final_st_bf16, ascend::ToAclDtype(final_state->dtype()), t_fst, stream);
        }
      } else if (initial_state_indices.has_value()) {
        write_pool(*initial_state_indices);
      } else {
        auto t_st_slice = ascend::qwen4::MakeStridedTensor(
            {num_reqs, Hv, Dv, Dk},
            {static_cast<int64_t>(initial_state.strides()[0]),
             static_cast<int64_t>(initial_state.strides()[1]),
             static_cast<int64_t>(initial_state.strides()[2]),
             static_cast<int64_t>(initial_state.strides()[3])},
            st_adt, initial_state.data());
        ascend::qwen4::RunCopy(t_st_slice, t_st_out, stream);
      }
      return;
    }

    // Fallback host path for non-128 head dims.
    const DataType q_dt = q.dtype();
    const DataType k_dt = k.dtype();
    const DataType v_dt = v.dtype();
    const DataType g_dt = g.dtype();
    const DataType b_dt = beta.dtype();
    const DataType st_dt = initial_state.dtype();
    const DataType out_dt = out.dtype();

    const size_t q_elem = ascend::qwen4::ElemBytes(q_dt);
    const size_t k_elem = ascend::qwen4::ElemBytes(k_dt);
    const size_t v_elem = ascend::qwen4::ElemBytes(v_dt);
    const size_t g_elem = ascend::qwen4::ElemBytes(g_dt);
    const size_t b_elem = ascend::qwen4::ElemBytes(b_dt);
    const size_t st_elem = ascend::qwen4::ElemBytes(st_dt);
    const size_t out_elem = ascend::qwen4::ElemBytes(out_dt);

    const size_t hv_per_hk = static_cast<size_t>(Hv / Hk);
    auto span = [](const Tensor& t) -> size_t {
      if (t.numel() == 0) return 0;
      size_t m = 0;
      for (size_t d = 0; d < t.ndim(); ++d) {
        if (t.shape()[d] > 1) m += (t.shape()[d] - 1) * static_cast<size_t>(t.strides()[d]);
      }
      return m + 1;
    };

    auto q_h = ascend::qwen4::CopyD2HBytes(q.data(), span(q) * q_elem, stream);
    auto k_h = ascend::qwen4::CopyD2HBytes(k.data(), span(k) * k_elem, stream);
    auto v_h = ascend::qwen4::CopyD2HBytes(v.data(), span(v) * v_elem, stream);
    auto g_h = ascend::qwen4::CopyD2HBytes(g.data(), span(g) * g_elem, stream);
    auto b_h = ascend::qwen4::CopyD2HBytes(beta.data(), span(beta) * b_elem, stream);

    std::vector<int64_t> cu_h, init_idx, final_idx;
    if (cu_seqlens.has_value()) cu_h = ascend::qwen4::ReadIndices(*cu_seqlens, stream);
    if (initial_state_indices.has_value()) init_idx = ascend::qwen4::ReadIndices(*initial_state_indices, stream);
    if (final_state_indices.has_value()) final_idx = ascend::qwen4::ReadIndices(*final_state_indices, stream);

    const size_t st_s0 = static_cast<size_t>(initial_state.strides()[0]);
    const size_t st_s1 = static_cast<size_t>(initial_state.strides()[1]);
    const size_t st_s2 = static_cast<size_t>(initial_state.strides()[2]);
    const size_t st_s3 = static_cast<size_t>(initial_state.strides()[3]);
    const size_t slot_elems = static_cast<size_t>(Hv * Dv * Dk);
    const size_t slot_bytes = slot_elems * st_elem;
    auto* st_dev = static_cast<uint8_t*>(initial_state.data());
    auto* fst_dev = final_state.has_value()
                        ? static_cast<uint8_t*>(final_state->data())
                        : st_dev;

    std::vector<uint8_t> out_h(span(out) * out_elem, 0);
    std::vector<float> q_loc(static_cast<size_t>(Dk)), k_loc(static_cast<size_t>(Dk)), S(static_cast<size_t>(Dv * Dk));
    std::vector<uint8_t> slot_buf(slot_bytes);

    for (size_t req = 0; req < static_cast<size_t>(num_reqs); ++req) {
      const size_t bi = cu_seqlens.has_value() ? 0 : req;
      const int64_t t_begin = cu_seqlens.has_value() ? cu_h[req] : 0;
      const int64_t t_end = cu_seqlens.has_value() ? cu_h[req + 1] : T;
      if (t_begin < 0 || t_end < t_begin || t_end > T) continue;

      const int64_t r_slot = initial_state_indices.has_value() ? init_idx[req] : static_cast<int64_t>(req);
      const int64_t w_slot = final_state_indices.has_value() ? final_idx[req] : static_cast<int64_t>(req);
      if (r_slot < 0 || r_slot >= pool) continue;

      aclrtMemcpy(slot_buf.data(), slot_bytes,
                  st_dev + static_cast<size_t>(r_slot) * st_s0 * st_elem,
                  slot_bytes, ACL_MEMCPY_DEVICE_TO_HOST);

      for (size_t hv = 0; hv < static_cast<size_t>(Hv); ++hv) {
        const size_t hk = hv / hv_per_hk;
        for (size_t dv = 0; dv < static_cast<size_t>(Dv); ++dv) {
          const size_t s_row = hv * st_s1 + dv * st_s2;
          for (size_t dk = 0; dk < static_cast<size_t>(Dk); ++dk) {
            S[dv * static_cast<size_t>(Dk) + dk] = ascend::qwen4::LoadScalar(slot_buf.data(), s_row + dk * st_s3, st_dt);
          }
        }
        for (int64_t ti = t_begin; ti < t_end; ++ti) {
          const size_t t_u = static_cast<size_t>(ti);
          const size_t q_base = bi * static_cast<size_t>(q.strides()[0]) + t_u * static_cast<size_t>(q.strides()[1]) + hk * static_cast<size_t>(q.strides()[2]);
          const size_t k_base = bi * static_cast<size_t>(k.strides()[0]) + t_u * static_cast<size_t>(k.strides()[1]) + hk * static_cast<size_t>(k.strides()[2]);
          const size_t v_base = bi * static_cast<size_t>(v.strides()[0]) + t_u * static_cast<size_t>(v.strides()[1]) + hv * static_cast<size_t>(v.strides()[2]);
          const size_t o_base = bi * static_cast<size_t>(out.strides()[0]) + t_u * static_cast<size_t>(out.strides()[1]) + hv * static_cast<size_t>(out.strides()[2]);
          const size_t g_off = bi * static_cast<size_t>(g.strides()[0]) + t_u * static_cast<size_t>(g.strides()[1]) + hv * static_cast<size_t>(g.strides()[2]);
          const size_t b_off = bi * static_cast<size_t>(beta.strides()[0]) + t_u * static_cast<size_t>(beta.strides()[1]) + hv * static_cast<size_t>(beta.strides()[2]);

          float q_ss = 0.0f, k_ss = 0.0f;
          for (size_t dk = 0; dk < static_cast<size_t>(Dk); ++dk) {
            q_loc[dk] = ascend::qwen4::LoadScalar(q_h.data(), q_base + dk, q_dt);
            k_loc[dk] = ascend::qwen4::LoadScalar(k_h.data(), k_base + dk, k_dt);
            q_ss += q_loc[dk] * q_loc[dk];
            k_ss += k_loc[dk] * k_loc[dk];
          }
          const float qn = use_qk_l2norm ? (1.0f / std::sqrt(q_ss + 1e-6f)) : 1.0f;
          const float kn = use_qk_l2norm ? (1.0f / std::sqrt(k_ss + 1e-6f)) : 1.0f;
          for (size_t dk = 0; dk < static_cast<size_t>(Dk); ++dk) {
            q_loc[dk] *= qn * q_scale;
            k_loc[dk] *= kn;
          }
          const float decay = std::exp(ascend::qwen4::LoadScalar(g_h.data(), g_off, g_dt));
          const float bval = ascend::qwen4::LoadScalar(b_h.data(), b_off, b_dt);
          for (size_t dv = 0; dv < static_cast<size_t>(Dv); ++dv) {
            float kv_mem = 0.0f;
            for (size_t dk = 0; dk < static_cast<size_t>(Dk); ++dk) {
              S[dv * static_cast<size_t>(Dk) + dk] *= decay;
              kv_mem += S[dv * static_cast<size_t>(Dk) + dk] * k_loc[dk];
            }
            const float vv = ascend::qwen4::LoadScalar(v_h.data(), v_base + dv, v_dt);
            const float delta = bval * (vv - kv_mem);
            float o_val = 0.0f;
            for (size_t dk = 0; dk < static_cast<size_t>(Dk); ++dk) {
              S[dv * static_cast<size_t>(Dk) + dk] += delta * k_loc[dk];
              o_val += S[dv * static_cast<size_t>(Dk) + dk] * q_loc[dk];
            }
            ascend::qwen4::StoreScalar(out_h.data(), o_base + dv, out_dt, o_val);
          }
        }
        for (size_t dv = 0; dv < static_cast<size_t>(Dv); ++dv) {
          const size_t s_row = hv * st_s1 + dv * st_s2;
          for (size_t dk = 0; dk < static_cast<size_t>(Dk); ++dk) {
            ascend::qwen4::StoreScalar(slot_buf.data(), s_row + dk * st_s3, st_dt, S[dv * static_cast<size_t>(Dk) + dk]);
          }
        }
      }
      if (final_state_indices.has_value()) {
        if (w_slot >= 0 && w_slot < pool) {
          aclrtMemcpy(st_dev + static_cast<size_t>(w_slot) * st_s0 * st_elem,
                      slot_bytes, slot_buf.data(), slot_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        }
      } else if (final_state.has_value()) {
        const size_t f_s0 = static_cast<size_t>(final_state->strides()[0]);
        aclrtMemcpy(fst_dev + req * f_s0 * st_elem, slot_bytes, slot_buf.data(), slot_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
      } else {
        aclrtMemcpy(st_dev + static_cast<size_t>(r_slot) * st_s0 * st_elem,
                    slot_bytes, slot_buf.data(), slot_bytes, ACL_MEMCPY_HOST_TO_DEVICE);
      }
    }
    ascend::qwen4::CopyH2DBytes(out.data(), out_h.data(), out_h.size(), stream);
  }
};

}  // namespace infini::ops

#endif
