#ifndef INFINI_OPS_ASCEND_HC_BLOCK_GATE_KERNEL_H_
#define INFINI_OPS_ASCEND_HC_BLOCK_GATE_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#include "aclrtlaunch_qwen4_hc_block_gate_bf16.h"
#include "base/hc_block_gate.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<HcBlockGate, Device::Type::kAscend> : public HcBlockGate {
 public:
  Operator(const Tensor up, const Tensor normed, const Tensor inject_logits,
           size_t hidden_size, size_t hc_count, Tensor mixed_out,
           Tensor inject_out)
      : HcBlockGate(up, normed, inject_logits, hidden_size, hc_count, mixed_out,
                    inject_out) {}

  bool capture_safe() const override { return true; }

  void operator()(const Tensor up, const Tensor normed,
                  const Tensor inject_logits, size_t hidden_size,
                  size_t hc_count, Tensor mixed_out,
                  Tensor inject_out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const size_t rows = up.numel() / (hidden_size * hc_count);
    if (rows == 0) return;

    const int64_t inj_stride =
        inject_logits.ndim() > 1
            ? static_cast<int64_t>(
                  inject_logits.strides()[inject_logits.ndim() - 2])
            : static_cast<int64_t>(hc_count);
    const int64_t inj_inner =
        inject_logits.ndim() > 0
            ? static_cast<int64_t>(
                  inject_logits.strides()[inject_logits.ndim() - 1])
            : 1;

    if (up.IsContiguous() && normed.IsContiguous() && hidden_size == 2048 && hc_count == 4 && up.dtype() == DataType::kBFloat16 &&
        normed.dtype() == DataType::kBFloat16 &&
        inject_logits.dtype() == DataType::kBFloat16 &&
        mixed_out.dtype() == DataType::kBFloat16 &&
        inject_out.dtype() == DataType::kBFloat16 && inj_inner == 1 &&
        hidden_size > 0 && (hidden_size % 64 == 0) && hc_count > 0 &&
        hc_count <= 16) {
      const size_t tile_elems =
          (rows >= 48 && hidden_size <= 2048)        ? hidden_size
          : (rows >= 12 && (hidden_size % 512 == 0)) ? 512
          : (rows >= 4 && (hidden_size % 256 == 0))  ? 256
                                                     : 64;
      const size_t chunk_rows = (rows >= 64) ? 64 : 16;
      const int64_t total_tiles = static_cast<int64_t>(std::max(
          rows * (hidden_size / tile_elems), (rows + chunk_rows - 1) / chunk_rows));
      const uint32_t block_dim =
          static_cast<uint32_t>(std::min<int64_t>(48, total_tiles));
      const auto ret = aclrtlaunch_qwen4_hc_block_gate_bf16(
          block_dim, stream, const_cast<void*>(up.data()),
          const_cast<void*>(normed.data()),
          const_cast<void*>(inject_logits.data()), mixed_out.data(),
          inject_out.data(), static_cast<int64_t>(rows),
          static_cast<int64_t>(hidden_size), static_cast<int64_t>(hc_count),
          inj_stride);
      ascend::CheckAcl(ret, "qwen4_hc_block_gate_bf16 execution");
      return;
    }

    const aclDataType adt = ascend::ToAclDtype(up.dtype());
    const size_t elem = ascend::qwen4::ElemBytes(up.dtype());
    const size_t b0_bytes =
        ascend::qwen4::Align256(rows * hc_count * hidden_size * elem);
    const size_t b1_bytes = b0_bytes;
    const size_t inj_bytes = ascend::qwen4::Align256(rows * hc_count * elem);
    auto& tmp = ascend::GetWorkspacePool().Ensure(
        stream, b0_bytes + b1_bytes + inj_bytes, "qwen4_tmp");
    auto* base = static_cast<uint8_t*>(tmp.buf);
    void* sig_up_ptr = base;
    void* prod_ptr = base + b0_bytes;
    void* sig_inj_ptr = base + b0_bytes + b1_bytes;

    auto t_up = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(hc_count),
         static_cast<int64_t>(hidden_size)},
        adt, const_cast<void*>(up.data()));
    auto t_norm = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(hc_count),
         static_cast<int64_t>(hidden_size)},
        adt, const_cast<void*>(normed.data()));
    auto t_sig_up = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(hc_count),
         static_cast<int64_t>(hidden_size)},
        adt, sig_up_ptr);
    auto t_prod = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(hc_count),
         static_cast<int64_t>(hidden_size)},
        adt, prod_ptr);
    auto t_mixed = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(hidden_size)}, adt,
        mixed_out.data());

    ascend::qwen4::RunSigmoid(t_up, t_sig_up, stream);
    ascend::qwen4::RunMul(t_sig_up, t_norm, t_prod, stream);
    ascend::qwen4::RunMean(t_prod, {1}, false, adt, t_mixed, stream);

    auto t_inj = ascend::qwen4::MakeStridedTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(hc_count)},
        {inj_stride, 1}, adt, const_cast<void*>(inject_logits.data()));
    auto t_sig_inj = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(hc_count)}, adt,
        sig_inj_ptr);
    auto t_inj_out = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(hc_count)}, adt,
        inject_out.data());

    ascend::qwen4::RunSigmoid(t_inj, t_sig_inj, stream);
    ascend::qwen4::RunMuls(t_sig_inj, 2.0f, t_inj_out, stream);
  }
};

}  // namespace infini::ops

#endif
