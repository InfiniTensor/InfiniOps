#ifndef INFINI_OPS_ASCEND_CAUSAL_CONV1D_KERNEL_H_
#define INFINI_OPS_ASCEND_CAUSAL_CONV1D_KERNEL_H_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclrtlaunch_qwen4_causal_conv1d_decode_bf16.h"
#include "base/causal_conv1d.h"
#include "native/ascend/common.h"
#include "native/ascend/fla_gdn_.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<CausalConv1d, Device::Type::kAscend> : public CausalConv1d {
 public:
  Operator(const Tensor qkv, const Tensor weight, Tensor conv_state,
           const std::optional<Tensor> bias,
           const std::optional<Tensor> cu_seqlens,
           const std::optional<Tensor> initial_state_indices,
           const std::optional<Tensor> final_state_indices, Tensor out,
           std::optional<Tensor> final_conv_state)
      : CausalConv1d(qkv, weight, conv_state, bias, cu_seqlens,
                     initial_state_indices, final_state_indices, out,
                     final_conv_state),
        is_decode_(qkv.shape()[1] == 1 &&
                   (!cu_seqlens || (qkv.shape()[0] == 1 && cu_seqlens->numel() == 2))) {
    const auto C = qkv.shape()[2];
    // Packed decode is [1, requests, C]. The device kernel reads offsets
    // and both state-index vectors on every replay.
    const bool packed = cu_seqlens && cu_seqlens->IsContiguous() &&
                        (cu_seqlens->dtype() == DataType::kInt32 ||
                         cu_seqlens->dtype() == DataType::kInt64) &&
                        cu_seqlens->numel() == qkv.shape()[1] + 1;
    custom_decode_ =
          qkv.shape()[0] == 1 && C == 2048 &&
          (packed || (!cu_seqlens && is_decode_)) &&
          !final_conv_state.has_value() &&
          qkv.dtype() == DataType::kBFloat16 &&
          out.dtype() == DataType::kBFloat16 &&
          (conv_state.dtype() == DataType::kBFloat16 ||
           conv_state.dtype() == DataType::kFloat32) &&
          (weight.dtype() == DataType::kBFloat16 ||
           weight.dtype() == DataType::kFloat32) &&
          (!bias.has_value() ||
           ((bias->dtype() == DataType::kBFloat16 ||
             bias->dtype() == DataType::kFloat32) &&
            bias->strides()[0] == 1)) &&
          qkv.strides()[2] == 1 && out.strides()[2] == 1 &&
          (out.strides()[1] % 16 == 0) && conv_state.strides()[1] == 3 &&
          conv_state.strides()[2] == 1 && (conv_state.strides()[0] % 16 == 0) &&
          weight.strides()[0] == 4 && weight.strides()[2] == 1 && C > 0 &&
          (C % 64 == 0);
  }

  static bool CValid(const Tensor& qkv) {
    const int64_t C = static_cast<int64_t>(qkv.shape()[2]);
    return C > 0 && (C % 64 == 0) && qkv.strides()[2] == 1;
  }

  // Dense decode uses only device indices and ACLNN operations.
  bool capture_safe() const override { return is_decode_ || custom_decode_; }

  void operator()(const Tensor qkv, const Tensor weight, Tensor conv_state,
                  const std::optional<Tensor> bias,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_conv_state) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const bool apply_silu =
        config_ptr_ && CausalConv1dConfig::ApplySilu(*config_ptr_);
    const int64_t B = static_cast<int64_t>(qkv.shape()[0]);
    const int64_t tokens = static_cast<int64_t>(qkv.shape()[1]);
    const int64_t C = static_cast<int64_t>(qkv.shape()[2]);
    const int64_t pool = static_cast<int64_t>(conv_state.shape()[0]);
    if (B == 0 || tokens == 0) return;

    // Fast pure-NPU path (100% capture-safe, supports [B,1,C], [1,L,C], AND varlen [1,total_toks,C] with cu_seqlens).
    const bool varlen_any =
        cu_seqlens.has_value() && B == 1 &&
        cu_seqlens->numel() >= 2 &&
        cu_seqlens->IsContiguous() &&
        (cu_seqlens->dtype() == DataType::kInt32 ||
         cu_seqlens->dtype() == DataType::kInt64);
    const bool dense_b1_prefill =
        (!cu_seqlens.has_value() && B == 1 && tokens > 1);
    if (custom_decode_) {
      const int64_t reqs =
          varlen_any ? static_cast<int64_t>(cu_seqlens->numel() - 1) : B;
      const int64_t total_toks =
          (varlen_any || dense_b1_prefill) ? tokens : B;
      const int64_t qkv_step =
          (varlen_any || dense_b1_prefill)
              ? static_cast<int64_t>(qkv.strides()[1])
              : static_cast<int64_t>(qkv.strides()[0]);
      const int64_t out_step =
          (varlen_any || dense_b1_prefill)
              ? static_cast<int64_t>(out.strides()[1])
              : static_cast<int64_t>(out.strides()[0]);
      const int64_t total_tiles = reqs * (C / 64);
      const uint32_t block_dim =
          static_cast<uint32_t>(std::min<int64_t>(48, total_tiles));
      const auto ret = aclrtlaunch_qwen4_causal_conv1d_decode_bf16(
          block_dim, stream, const_cast<void*>(qkv.data()),
          const_cast<void*>(weight.data()), conv_state.data(),
          bias.has_value() ? const_cast<void*>(bias->data()) : nullptr,
          initial_state_indices.has_value()
              ? const_cast<void*>(initial_state_indices->data())
              : nullptr,
          final_state_indices.has_value()
              ? const_cast<void*>(final_state_indices->data())
              : nullptr,
          varlen_any ? const_cast<void*>(cu_seqlens->data()) : nullptr,
          out.data(), reqs, total_toks, C, pool, qkv_step, out_step,
          static_cast<int64_t>(conv_state.strides()[0]),
          bias.has_value() ? 1 : 0, apply_silu ? 1 : 0,
          (conv_state.dtype() == DataType::kFloat32) ? 1 : 0,
          (weight.dtype() == DataType::kFloat32) ? 1 : 0,
          (bias.has_value() && bias->dtype() == DataType::kFloat32) ? 1 : 0,
          initial_state_indices.has_value() ? 1 : 0,
          (initial_state_indices.has_value() &&
           initial_state_indices->dtype() == DataType::kInt32)
              ? 1
              : 0,
          initial_state_indices.has_value()
              ? static_cast<int64_t>(initial_state_indices->strides()[0])
              : 1,
          final_state_indices.has_value() ? 1 : 0,
          (final_state_indices.has_value() &&
           final_state_indices->dtype() == DataType::kInt32)
              ? 1
              : 0,
          final_state_indices.has_value()
              ? static_cast<int64_t>(final_state_indices->strides()[0])
              : 1,
          varlen_any ? 1 : 0,
          (varlen_any && cu_seqlens->dtype() == DataType::kInt32) ? 1 : 0);
      ascend::CheckAcl(ret, "qwen4_causal_conv1d_decode_bf16 execution");
      return;
    }

    // A packed single-token request has offsets [0, 1]. Keep both
    // state indices on device so replay follows request slot changes.
    if (is_decode_) {
      const aclDataType st_adt = ascend::ToAclDtype(conv_state.dtype());
      const size_t st_elem = ascend::qwen4::ElemBytes(conv_state.dtype());

      const size_t st_raw_b = ascend::qwen4::Align256(static_cast<size_t>(B * C * 3) * st_elem);
      const size_t st_f32_b = ascend::qwen4::Align256(static_cast<size_t>(B * C * 3) * sizeof(float));
      const size_t qkv_f32_b = ascend::qwen4::Align256(static_cast<size_t>(B * C) * sizeof(float));
      const size_t win_f32_b = ascend::qwen4::Align256(static_cast<size_t>(B * C * 4) * sizeof(float));
      const size_t w_f32_b = ascend::qwen4::Align256(static_cast<size_t>(C * 4) * sizeof(float));
      const size_t b_f32_b = ascend::qwen4::Align256(static_cast<size_t>(C) * sizeof(float));

      auto& tmp = ascend::GetWorkspacePool().Ensure(
          stream, st_raw_b + st_f32_b + 2 * qkv_f32_b + 2 * win_f32_b + w_f32_b + b_f32_b,
          "qwen4_tmp");
      auto* ptr = static_cast<uint8_t*>(tmp.buf);
      auto alloc = [&](size_t bytes) -> void* {
        void* p = ptr;
        ptr += bytes;
        return p;
      };
      void* st_raw_p = alloc(st_raw_b);
      void* st_f32_p = alloc(st_f32_b);
      void* qkv_f32_p = alloc(qkv_f32_b);
      void* acc_f32_p = alloc(qkv_f32_b);
      void* win_f32_p = alloc(win_f32_b);
      void* prod_f32_p = alloc(win_f32_b);
      void* w_f32_p = alloc(w_f32_b);
      void* b_f32_p = alloc(b_f32_b);

      auto t_pool = ascend::qwen4::MakeStridedTensor(
          {pool, C, 3},
          {static_cast<int64_t>(conv_state.strides()[0]),
           static_cast<int64_t>(conv_state.strides()[1]),
           static_cast<int64_t>(conv_state.strides()[2])},
          st_adt, conv_state.data());
      auto t_st_f32 = ascend::qwen4::MakeContigTensor({B, C, 3}, ACL_FLOAT, st_f32_p);

      if (initial_state_indices.has_value()) {
        auto t_idx = ascend::qwen4::MakeStridedTensor(
            {B}, {static_cast<int64_t>(initial_state_indices->strides()[0])},
            ascend::ToAclDtype(initial_state_indices->dtype()),
            const_cast<void*>(initial_state_indices->data()));
        if (conv_state.dtype() == DataType::kFloat32) {
          ascend::qwen4::RunIndexSelect(t_pool, 0, t_idx, t_st_f32, stream);
        } else {
          auto t_st_raw = ascend::qwen4::MakeContigTensor({B, C, 3}, st_adt, st_raw_p);
          ascend::qwen4::RunIndexSelect(t_pool, 0, t_idx, t_st_raw, stream);
          ascend::qwen4::RunCast(t_st_raw, ACL_FLOAT, t_st_f32, stream);
        }
      } else {
        auto t_st_slice = ascend::qwen4::MakeStridedTensor(
            {B, C, 3},
            {static_cast<int64_t>(conv_state.strides()[0]),
             static_cast<int64_t>(conv_state.strides()[1]),
             static_cast<int64_t>(conv_state.strides()[2])},
            st_adt, conv_state.data());
        if (conv_state.dtype() == DataType::kFloat32) {
          ascend::qwen4::RunCopy(t_st_f32, t_st_slice, stream);
        } else {
          ascend::qwen4::RunCast(t_st_slice, ACL_FLOAT, t_st_f32, stream);
        }
      }

      // Cast qkv [B, C, 1] -> FP32
      auto t_qkv_in = ascend::qwen4::MakeStridedTensor(
          {B, C, 1},
          {static_cast<int64_t>(qkv.strides()[0]),
           static_cast<int64_t>(qkv.strides()[2]), 1},
          ascend::ToAclDtype(qkv.dtype()), const_cast<void*>(qkv.data()));
      auto t_qkv_f32 = ascend::qwen4::MakeContigTensor({B, C, 1}, ACL_FLOAT, qkv_f32_p);
      ascend::qwen4::RunCast(t_qkv_in, ACL_FLOAT, t_qkv_f32, stream);

      // Assemble 4-tap window [B, C, 4] = [st[:, :, 0:3], qkv[:, :, 0:1]]
      auto t_win_left = ascend::qwen4::MakeStridedTensor(
          {B, C, 3}, {C * 4, 4, 1}, ACL_FLOAT, win_f32_p, 0);
      auto t_win_right = ascend::qwen4::MakeStridedTensor(
          {B, C, 1}, {C * 4, 4, 1}, ACL_FLOAT, win_f32_p, 3);
      ascend::qwen4::RunCopy(t_win_left, t_st_f32, stream);
      ascend::qwen4::RunCopy(t_win_right, t_qkv_f32, stream);

      // Cast weight [1, C, 4] -> FP32
      auto t_w_in = ascend::qwen4::MakeStridedTensor(
          {1, C, 4},
          {0, static_cast<int64_t>(weight.strides()[0]),
           static_cast<int64_t>(weight.strides()[2])},
          ascend::ToAclDtype(weight.dtype()), const_cast<void*>(weight.data()));
      auto t_w_f32 = ascend::qwen4::MakeContigTensor({1, C, 4}, ACL_FLOAT, w_f32_p);
      ascend::qwen4::RunCast(t_w_in, ACL_FLOAT, t_w_f32, stream);

      auto t_win = ascend::qwen4::MakeContigTensor({B, C, 4}, ACL_FLOAT, win_f32_p);
      auto t_prod = ascend::qwen4::MakeContigTensor({B, C, 4}, ACL_FLOAT, prod_f32_p);
      auto t_acc = ascend::qwen4::MakeContigTensor({B, C}, ACL_FLOAT, acc_f32_p);

      ascend::qwen4::RunMul(t_win, t_w_f32, t_prod, stream);
      ascend::qwen4::RunReduceSum(t_prod, {2}, false, ACL_FLOAT, t_acc, stream);

      if (bias.has_value()) {
        auto t_b_in = ascend::qwen4::MakeStridedTensor(
            {1, C}, {0, static_cast<int64_t>(bias->strides()[0])},
            ascend::ToAclDtype(bias->dtype()), const_cast<void*>(bias->data()));
        auto t_b_f32 = ascend::qwen4::MakeContigTensor({1, C}, ACL_FLOAT, b_f32_p);
        ascend::qwen4::RunCast(t_b_in, ACL_FLOAT, t_b_f32, stream);
        ascend::qwen4::RunAdd(t_acc, t_b_f32, 1.0f, t_acc, stream);
      }
      if (apply_silu) {
        ascend::qwen4::RunSilu(t_acc, t_acc, stream);
      }

      // Cast acc -> out [B, 1, C]
      auto t_acc3 = ascend::qwen4::MakeContigTensor({B, 1, C}, ACL_FLOAT, acc_f32_p);
      auto t_out3 = ascend::qwen4::MakeStridedTensor(
          {B, 1, C},
          {static_cast<int64_t>(out.strides()[0]),
           static_cast<int64_t>(out.strides()[1]),
           static_cast<int64_t>(out.strides()[2])},
          ascend::ToAclDtype(out.dtype()), out.data());
      if (out.dtype() == DataType::kFloat32) {
        ascend::qwen4::RunCopy(t_out3, t_acc3, stream);
      } else {
        ascend::qwen4::RunCast(t_acc3, ascend::ToAclDtype(out.dtype()), t_out3, stream);
      }

      // New conv_state = win[:, :, 1:4] -> cast to st_adt -> write back
      auto t_win_new = ascend::qwen4::MakeStridedTensor(
          {B, C, 3}, {C * 4, 4, 1}, ACL_FLOAT, win_f32_p, 1);
      auto t_new_st_raw = ascend::qwen4::MakeContigTensor({B, C, 3}, st_adt, st_raw_p);
      if (conv_state.dtype() == DataType::kFloat32) {
        ascend::qwen4::RunCopy(t_new_st_raw, t_win_new, stream);
      } else {
        ascend::qwen4::RunCast(t_win_new, st_adt, t_new_st_raw, stream);
      }

      auto write_pool = [&](const Tensor& idx_t) {
        auto t_widx = ascend::qwen4::MakeStridedTensor(
            {B}, {static_cast<int64_t>(idx_t.strides()[0])},
            ascend::ToAclDtype(idx_t.dtype()), const_cast<void*>(idx_t.data()));
        ascend::qwen4::RunInplaceIndexCopy(t_pool, 0, t_widx, t_new_st_raw, stream);
      };

      if (final_state_indices.has_value()) {
        write_pool(*final_state_indices);
      } else if (final_conv_state.has_value()) {
        auto t_fst = ascend::qwen4::MakeStridedTensor(
            {B, C, 3},
            {static_cast<int64_t>(final_conv_state->strides()[0]),
             static_cast<int64_t>(final_conv_state->strides()[1]),
             static_cast<int64_t>(final_conv_state->strides()[2])},
            ascend::ToAclDtype(final_conv_state->dtype()), final_conv_state->data());
        ascend::qwen4::RunCopy(t_fst, t_new_st_raw, stream);
      } else if (initial_state_indices.has_value()) {
        write_pool(*initial_state_indices);
      } else {
        auto t_st_slice = ascend::qwen4::MakeStridedTensor(
            {B, C, 3},
            {static_cast<int64_t>(conv_state.strides()[0]),
             static_cast<int64_t>(conv_state.strides()[1]),
             static_cast<int64_t>(conv_state.strides()[2])},
            st_adt, conv_state.data());
        ascend::qwen4::RunCopy(t_st_slice, t_new_st_raw, stream);
      }
      return;
    }

    // Pure-NPU ACLNN Prefill / varlen path (zero host tensor copies).
    const aclDataType st_adt = ascend::ToAclDtype(conv_state.dtype());
    const aclDataType qkv_adt = ascend::ToAclDtype(qkv.dtype());
    const aclDataType out_adt = ascend::ToAclDtype(out.dtype());
    const size_t st_elem = ascend::qwen4::ElemBytes(conv_state.dtype());
    const size_t qkv_elem = ascend::qwen4::ElemBytes(qkv.dtype());
    const size_t out_elem = ascend::qwen4::ElemBytes(out.dtype());

    const size_t requests = cu_seqlens.has_value()
                                ? (cu_seqlens->numel() - 1)
                                : static_cast<size_t>(B);
    if (requests == 0) return;

    std::vector<int64_t> cu_h, init_idx, final_idx;
    if (cu_seqlens.has_value()) cu_h = ascend::qwen4::ReadIndices(*cu_seqlens, stream);
    if (initial_state_indices.has_value()) init_idx = ascend::qwen4::ReadIndices(*initial_state_indices, stream);
    if (final_state_indices.has_value()) final_idx = ascend::qwen4::ReadIndices(*final_state_indices, stream);

    int64_t max_len = 0;
    for (size_t req = 0; req < requests; ++req) {
      const int64_t begin = cu_seqlens.has_value() ? cu_h[req] : 0;
      const int64_t end = cu_seqlens.has_value() ? cu_h[req + 1] : tokens;
      if (begin >= 0 && end >= begin && end <= tokens && (end - begin) > max_len) {
        max_len = end - begin;
      }
    }
    if (max_len <= 0) return;

    // FLA expects [T,C], [W,C] and [N,W-1,C]. Stage all input rows
    // before writing any destination, including when requests swap slots.
    const auto valid_slots = [pool](const std::vector<int64_t>& slots) {
      return std::all_of(slots.begin(), slots.end(),
                         [pool](int64_t i) { return i >= 0 && i < pool; });
    };
    if (ascend::qwen4::UseFlaOpApi() && CValid(qkv) && !bias &&
        qkv_adt == ACL_BF16 && st_adt == ACL_BF16 && out_adt == ACL_BF16 &&
        weight.dtype() == DataType::kBFloat16 && weight.size(2) == 4 &&
        qkv.IsContiguous() && out.IsContiguous() && weight.IsContiguous() &&
        conv_state.IsContiguous() && final_state_indices &&
        valid_slots(init_idx) && valid_slots(final_idx) &&
        (!cu_seqlens || (cu_h.front() == 0 && cu_h.back() == tokens &&
                         std::is_sorted(cu_h.begin(), cu_h.end())))) {
      using namespace ascend::qwen4;
      using Prepare = aclnnStatus (*)(
    const aclTensor *x,
    const aclTensor *weight,
    const aclTensor *biasOptional,
    const aclTensor *convStatesOptional,
    const aclTensor *queryStartLocOptional,
    const aclTensor *cacheIndicesOptional,
    const aclTensor *hasInitialStateOptional,
    const aclTensor *numAcceptedTokensOptional,
    const aclIntArray *queryStartLocCpuOptional,
    const aclIntArray *cacheIndicesCpuOptional,
    const aclIntArray *hasInitialStateCpuOptional,
    const aclIntArray *numAcceptedTokensCpuOptional,
    char *activationOptional,
    int64_t padSlotId,
    int64_t nullBlockId,
    int64_t runMode,
    int64_t headNum,
    int64_t maxQueryLen,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);
      static auto prepare = FlaSymbol<Prepare>("aclnnCausalConv1dGetWorkspaceSize");
      static auto launch = FlaSymbol<FlaLaunch>("aclnnCausalConv1d");
      const int64_t n = static_cast<int64_t>(requests);
      const size_t row_bytes = 3 * C * sizeof(uint16_t);
      auto& buf = ascend::GetWorkspacePool().Ensure(
          stream, (4 + 3 * requests) * C * sizeof(uint16_t), "fla_conv");
      auto* rows = static_cast<uint8_t*>(buf.buf) + 4 * C * sizeof(uint16_t);
      auto* pool_data = static_cast<uint8_t*>(conv_state.data());
      auto w = MakeContigTensor({4, C}, ACL_BF16, buf.buf);
      auto wt = MakeStridedTensor({4, C}, {1, 4}, ACL_BF16,
                                  const_cast<void*>(weight.data()));
      RunCopy(w, wt, stream);
      std::vector<int64_t> indices, has_state(requests, 1);
      if (!cu_seqlens) cu_h.push_back(0);
      for (int64_t r = 0; r < n; ++r) {
        if (!cu_seqlens) cu_h.push_back((r + 1) * tokens);
        indices.push_back(r);
        const int64_t src = initial_state_indices ? init_idx[r] : r;
        auto input = MakeStridedTensor({3, C}, {1, 3}, ACL_BF16,
                                       pool_data + src * row_bytes);
        auto dest = MakeContigTensor({3, C}, ACL_BF16, rows + r * row_bytes);
        RunCopy(dest, input, stream);
      }
      AclIntArrayGuard cu(aclCreateIntArray(cu_h.data(), cu_h.size()));
      AclIntArrayGuard idx(aclCreateIntArray(indices.data(), requests));
      AclIntArrayGuard init(aclCreateIntArray(has_state.data(), requests));
      auto x = MakeContigTensor({B * tokens, C}, ACL_BF16,
                                const_cast<void*>(qkv.data()));
      auto y = MakeContigTensor({B * tokens, C}, ACL_BF16, out.data());
      auto state = MakeContigTensor({n, 3, C}, ACL_BF16, rows);
      char silu[] = "silu", none[] = "none";
      uint64_t ws = 0;
      aclOpExecutor* exec = nullptr;
      ascend::CheckAcl(prepare(
          x, w, nullptr, state, nullptr, nullptr, nullptr, nullptr, cu, idx,
          init, nullptr, apply_silu ? silu : none, -1, -1, 0, 0, max_len,
          y, &ws, &exec), "FLA causal conv prepare");
      RunFlaOp("FLA causal conv", launch, ws, exec, stream);
      for (int64_t r = 0; r < n; ++r) {
        auto dest = MakeContigTensor({C, 3}, ACL_BF16,
                                    pool_data + final_idx[r] * row_bytes);
        auto transposed = MakeStridedTensor({C, 3}, {1, C}, ACL_BF16,
                                            rows + r * row_bytes);
        RunCopy(dest, transposed, stream);
      }
      return;
    }

    // Ascend 910C ships the causal-conv ACLNN headers without matching
    // binaries in some CANN distributions. Use the device primitives below.
    const size_t x_pad_b = ascend::qwen4::Align256(static_cast<size_t>((max_len + 3) * C) * sizeof(float));
    const size_t acc_b = ascend::qwen4::Align256(static_cast<size_t>(max_len * C) * sizeof(float));
    const size_t w_b = ascend::qwen4::Align256(static_cast<size_t>(4 * C) * sizeof(float));
    const size_t b_b = ascend::qwen4::Align256(static_cast<size_t>(C) * sizeof(float));

    auto& tmp = ascend::GetWorkspacePool().Ensure(
        stream, x_pad_b + 2 * acc_b + w_b + b_b, "qwen4_tmp");
    auto* ptr = static_cast<uint8_t*>(tmp.buf);
    auto alloc = [&](size_t bytes) -> void* {
      void* p = ptr;
      ptr += bytes;
      return p;
    };
    void* x_pad_p = alloc(x_pad_b);
    void* acc_p = alloc(acc_b);
    void* prod_p = alloc(acc_b);
    void* w_f32_p = alloc(w_b);
    void* b_f32_p = alloc(b_b);

    // Transpose & cast weight [C, 1, 4] -> [4, C] FP32 once.
    {
      auto t_w_in = ascend::qwen4::MakeStridedTensor(
          {4, C},
          {static_cast<int64_t>(weight.strides()[2]),
           static_cast<int64_t>(weight.strides()[0])},
          ascend::ToAclDtype(weight.dtype()), const_cast<void*>(weight.data()));
      auto t_w_f32 = ascend::qwen4::MakeContigTensor({4, C}, ACL_FLOAT, w_f32_p);
      if (weight.dtype() == DataType::kFloat32) {
        ascend::qwen4::RunCopy(t_w_f32, t_w_in, stream);
      } else {
        ascend::qwen4::RunCast(t_w_in, ACL_FLOAT, t_w_f32, stream);
      }
    }

    if (bias.has_value()) {
      auto t_b_in = ascend::qwen4::MakeStridedTensor(
          {1, C}, {0, static_cast<int64_t>(bias->strides()[0])},
          ascend::ToAclDtype(bias->dtype()), const_cast<void*>(bias->data()));
      auto t_b_f32 = ascend::qwen4::MakeContigTensor({1, C}, ACL_FLOAT, b_f32_p);
      if (bias->dtype() == DataType::kFloat32) {
        ascend::qwen4::RunCopy(t_b_f32, t_b_in, stream);
      } else {
        ascend::qwen4::RunCast(t_b_in, ACL_FLOAT, t_b_f32, stream);
      }
    }

    const int64_t st_s0 = static_cast<int64_t>(conv_state.strides()[0]);
    const int64_t st_s1 = static_cast<int64_t>(conv_state.strides()[1]);
    const int64_t st_s2 = static_cast<int64_t>(conv_state.strides()[2]);
    const int64_t qkv_s0 = static_cast<int64_t>(qkv.strides()[0]);
    const int64_t qkv_s1 = static_cast<int64_t>(qkv.strides()[1]);
    const int64_t qkv_s2 = static_cast<int64_t>(qkv.strides()[2]);
    const int64_t out_s0 = static_cast<int64_t>(out.strides()[0]);
    const int64_t out_s1 = static_cast<int64_t>(out.strides()[1]);
    const int64_t out_s2 = static_cast<int64_t>(out.strides()[2]);

    auto* st_dev = static_cast<uint8_t*>(conv_state.data());
    auto* qkv_dev = static_cast<uint8_t*>(const_cast<void*>(qkv.data()));
    auto* out_dev = static_cast<uint8_t*>(out.data());

    // Snapshot before any write: final indices may permute the input slots.
    const size_t row_bytes = static_cast<size_t>(3 * C) * sizeof(float);
    auto* prior = static_cast<uint8_t*>(ascend::GetWorkspacePool().Ensure(
        stream, requests * row_bytes, "causal_conv_history").buf);
    for (size_t req = 0; req < requests; ++req) {
      const int64_t slot = initial_state_indices ? init_idx[req] : static_cast<int64_t>(req);
      auto dest = ascend::qwen4::MakeContigTensor(
          {3, C}, ACL_FLOAT, prior + req * row_bytes);
      if (slot < 0 || slot >= pool) {
        ascend::qwen4::RunFillScalar(dest, 0.0f, stream);
        continue;
      }
      auto src = ascend::qwen4::MakeStridedTensor(
          {3, C}, {st_s2, st_s1}, st_adt, st_dev + slot * st_s0 * st_elem);
      if (st_adt == ACL_FLOAT)
        ascend::qwen4::RunCopy(dest, src, stream);
      else
        ascend::qwen4::RunCast(src, ACL_FLOAT, dest, stream);
    }

    for (size_t req = 0; req < requests; ++req) {
      const int64_t begin = cu_seqlens.has_value() ? cu_h[req] : 0;
      const int64_t end = cu_seqlens.has_value() ? cu_h[req + 1] : tokens;
      const int64_t batch = cu_seqlens.has_value() ? 0 : static_cast<int64_t>(req);
      if (begin < 0 || end <= begin || end > tokens) continue;
      const int64_t L = end - begin;

      const int64_t r_slot = initial_state_indices.has_value() ? init_idx[req] : static_cast<int64_t>(req);
      const int64_t w_slot = final_state_indices.has_value() ? final_idx[req] : static_cast<int64_t>(req);

      auto history = ascend::qwen4::MakeContigTensor(
          {3, C}, ACL_FLOAT, prior + req * row_bytes);
      auto prefix = ascend::qwen4::MakeContigTensor({3, C}, ACL_FLOAT, x_pad_p);
      ascend::qwen4::RunCopy(prefix, history, stream);

      // 2. Body x_pad[3:L+3, :] <- qkv[batch, begin:end, :] ([L, C])
      {
        void* q_p = qkv_dev + static_cast<size_t>(batch * qkv_s0 + begin * qkv_s1) * qkv_elem;
        auto t_q_in = ascend::qwen4::MakeStridedTensor({L, C}, {qkv_s1, qkv_s2}, qkv_adt, q_p);
        auto t_xp1 = ascend::qwen4::MakeStridedTensor({L, C}, {C, 1}, ACL_FLOAT, x_pad_p, 3 * C);
        if (qkv.dtype() == DataType::kFloat32) {
          ascend::qwen4::RunCopy(t_xp1, t_q_in, stream);
        } else {
          ascend::qwen4::RunCast(t_q_in, ACL_FLOAT, t_xp1, stream);
        }
      }

      // 3. 4-tap depthwise conv in FP32
      auto t_acc = ascend::qwen4::MakeContigTensor({L, C}, ACL_FLOAT, acc_p);
      auto t_prod = ascend::qwen4::MakeContigTensor({L, C}, ACL_FLOAT, prod_p);
      for (int64_t tap = 0; tap < 4; ++tap) {
        auto t_x_tap = ascend::qwen4::MakeStridedTensor({L, C}, {C, 1}, ACL_FLOAT, x_pad_p, tap * C);
        auto t_w_tap = ascend::qwen4::MakeStridedTensor({1, C}, {C, 1}, ACL_FLOAT, w_f32_p, tap * C);
        if (tap == 0) {
          ascend::qwen4::RunMul(t_x_tap, t_w_tap, t_acc, stream);
        } else {
          ascend::qwen4::RunMul(t_x_tap, t_w_tap, t_prod, stream);
          ascend::qwen4::RunAdd(t_acc, t_prod, 1.0f, t_acc, stream);
        }
      }

      if (bias.has_value()) {
        auto t_b_f32 = ascend::qwen4::MakeContigTensor({1, C}, ACL_FLOAT, b_f32_p);
        ascend::qwen4::RunAdd(t_acc, t_b_f32, 1.0f, t_acc, stream);
      }
      if (apply_silu) {
        ascend::qwen4::RunSilu(t_acc, t_acc, stream);
      }

      // 4. Cast acc -> out[batch, begin:end, :]
      {
        void* o_p = out_dev + static_cast<size_t>(batch * out_s0 + begin * out_s1) * out_elem;
        auto t_o_dst = ascend::qwen4::MakeStridedTensor({L, C}, {out_s1, out_s2}, out_adt, o_p);
        if (out.dtype() == DataType::kFloat32) {
          ascend::qwen4::RunCopy(t_o_dst, t_acc, stream);
        } else {
          ascend::qwen4::RunCast(t_acc, out_adt, t_o_dst, stream);
        }
      }

      // 5. Update conv_state <- x_pad[L:L+3, :]^T ([C, 3])
      auto t_new_st_t = ascend::qwen4::MakeStridedTensor({C, 3}, {1, C}, ACL_FLOAT, x_pad_p, L * C);
      auto write_slot = [&](void* dst_p, int64_t ds1, int64_t ds2, DataType d_dt) {
        auto t_dst = ascend::qwen4::MakeStridedTensor({C, 3}, {ds1, ds2}, ascend::ToAclDtype(d_dt), dst_p);
        if (d_dt == DataType::kFloat32) {
          ascend::qwen4::RunCopy(t_dst, t_new_st_t, stream);
        } else {
          ascend::qwen4::RunCast(t_new_st_t, ascend::ToAclDtype(d_dt), t_dst, stream);
        }
      };

      if (final_state_indices.has_value()) {
        if (w_slot >= 0 && w_slot < pool) {
          write_slot(st_dev + static_cast<size_t>(w_slot * st_s0) * st_elem, st_s1, st_s2, conv_state.dtype());
        }
      } else if (final_conv_state.has_value()) {
        const int64_t f_s0 = static_cast<int64_t>(final_conv_state->strides()[0]);
        const int64_t f_s1 = static_cast<int64_t>(final_conv_state->strides()[1]);
        const int64_t f_s2 = static_cast<int64_t>(final_conv_state->strides()[2]);
        const size_t f_elem = ascend::qwen4::ElemBytes(final_conv_state->dtype());
        auto* fst_dev = static_cast<uint8_t*>(final_conv_state->data());
        write_slot(fst_dev + static_cast<size_t>(static_cast<int64_t>(req) * f_s0) * f_elem,
                   f_s1, f_s2, final_conv_state->dtype());
      } else if (r_slot >= 0 && r_slot < pool) {
        write_slot(st_dev + static_cast<size_t>(r_slot * st_s0) * st_elem, st_s1, st_s2, conv_state.dtype());
      }
    }
  }

 private:
  bool is_decode_{false};
  bool custom_decode_{false};
};

}  // namespace infini::ops

#endif
