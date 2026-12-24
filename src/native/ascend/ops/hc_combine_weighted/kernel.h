#ifndef INFINI_OPS_ASCEND_HC_COMBINE_WEIGHTED_KERNEL_H_
#define INFINI_OPS_ASCEND_HC_COMBINE_WEIGHTED_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "acl/acl.h"
#include "aclrtlaunch_qwen4_hc_combine_rmsnorm_bf16.h"
#include "base/hc_combine_weighted.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/qwen4_host_utils_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<HcCombineWeighted, Device::Type::kAscend>
    : public HcCombineWeighted {
 public:
  Operator(const Tensor hyper_input, const Tensor block_output,
           const Tensor injection_weight, size_t hidden_size, size_t hc_count,
           Tensor out)
      : HcCombineWeighted(hyper_input, block_output, injection_weight,
                          hidden_size, hc_count, out) {}

  bool capture_safe() const override { return true; }

  void operator()(const Tensor hyper_input, const Tensor block_output,
                  const Tensor injection_weight, size_t hidden_size,
                  size_t hc_count, Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    const size_t hc_h = hc_count * hidden_size;
    const size_t rows = hyper_input.numel() / hc_h;
    if (rows == 0) return;

    if (hyper_input.dtype() == DataType::kBFloat16 &&
        block_output.dtype() == DataType::kBFloat16 &&
        injection_weight.dtype() == DataType::kBFloat16 &&
        out.dtype() == DataType::kBFloat16 && hidden_size > 0 &&
        hidden_size <= 4096 && (hidden_size % 64 == 0) && hc_count > 0) {
      const int64_t total_groups = static_cast<int64_t>(rows * hc_count);
      const uint32_t block_dim =
          static_cast<uint32_t>(std::min<int64_t>(48, total_groups));
      const auto ret = aclrtlaunch_qwen4_hc_combine_rmsnorm_bf16(
          block_dim, stream, const_cast<void*>(hyper_input.data()),
          const_cast<void*>(block_output.data()),
          const_cast<void*>(injection_weight.data()), nullptr, out.data(),
          nullptr, static_cast<int64_t>(rows),
          static_cast<int64_t>(hidden_size), static_cast<int64_t>(hc_count),
          1e-6f, /*has_combine=*/1, /*has_norm=*/0, 0, 0);
      ascend::CheckAcl(ret, "qwen4_hc_combine_rmsnorm_bf16 combine-only");
      return;
    }

    const aclDataType adt = ascend::ToAclDtype(hyper_input.dtype());
    const size_t elem = ascend::qwen4::ElemBytes(hyper_input.dtype());
    const size_t tmp_bytes = ascend::qwen4::Align256(rows * hc_h * elem);
    auto& tmp = ascend::GetWorkspacePool().Ensure(stream, tmp_bytes, "qwen4_tmp");

    auto t_hyp = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(hc_count),
         static_cast<int64_t>(hidden_size)},
        adt, const_cast<void*>(hyper_input.data()));
    auto t_blk = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), 1, static_cast<int64_t>(hidden_size)},
        adt, const_cast<void*>(block_output.data()));
    auto t_inj = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(hc_count), 1},
        adt, const_cast<void*>(injection_weight.data()));
    auto t_tmp = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(hc_count),
         static_cast<int64_t>(hidden_size)},
        adt, tmp.buf);
    auto t_out = ascend::qwen4::MakeContigTensor(
        {static_cast<int64_t>(rows), static_cast<int64_t>(hc_count),
         static_cast<int64_t>(hidden_size)},
        adt, out.data());

    ascend::qwen4::RunMul(t_blk, t_inj, t_tmp, stream);
    ascend::qwen4::RunAdd(t_hyp, t_tmp, 1.0f, t_out, stream);
  }
};

}  // namespace infini::ops

#endif
