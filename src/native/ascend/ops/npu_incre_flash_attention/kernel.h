#ifndef INFINI_OPS_ASCEND_NPU_INCRE_FLASH_ATTENTION_KERNEL_H_
#define INFINI_OPS_ASCEND_NPU_INCRE_FLASH_ATTENTION_KERNEL_H_

#include <memory>
#include <stdexcept>
#include <vector>

#if __has_include("aclnnop/aclnn_fused_infer_attention_score_v5.h")
#include "aclnnop/aclnn_fused_infer_attention_score_v5.h"
#endif
#include "aclnnop/aclnn_incre_flash_attention_v4.h"
#include "base/npu_incre_flash_attention.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<NpuIncreFlashAttention, Device::Type::kAscend, 0>
    : public NpuIncreFlashAttention {
 public:
  static Tensor Layout(Tensor t) {
    if (t.ndim() != 4 || !t.IsContiguous() ||
        (t.size(1) != 1 && t.size(2) != 1))
      throw std::invalid_argument("expected singleton BNSD head or sequence");
    return Tensor(t.data(),
                  Tensor::Shape{t.size(0), t.size(2), t.size(1), t.size(3)},
                  t.dtype(), t.device());
  }
  Operator(const Tensor query, const Tensor key, const Tensor value,
           const std::optional<Tensor> padding_mask,
           const std::optional<Tensor> atten_mask,
           const std::optional<Tensor> pse_shift,
           const std::optional<std::vector<int64_t>> actual_seq_lengths,
           const std::optional<Tensor> antiquant_scale,
           const std::optional<Tensor> antiquant_offset,
           const std::optional<Tensor> block_table,
           const std::optional<Tensor> dequant_scale1,
           const std::optional<Tensor> quant_scale1,
           const std::optional<Tensor> dequant_scale2,
           const std::optional<Tensor> quant_scale2,
           const std::optional<Tensor> quant_offset2,
           const std::optional<Tensor> kv_padding_size, const int64_t num_heads,
           const double scale_value, const std::string input_layout,
           const int64_t num_key_value_heads, const int64_t block_size,
           const int64_t inner_precise, Tensor out)
      : Operator(Layout(query), Layout(key), Layout(value), block_table.value(),
                 atten_mask.value(), scale_value, Layout(out)) {
    if (padding_mask || pse_shift || actual_seq_lengths || antiquant_scale ||
        antiquant_offset || dequant_scale1 || quant_scale1 || dequant_scale2 ||
        quant_scale2 || quant_offset2 || kv_padding_size ||
        num_heads != static_cast<int64_t>(query.size(1)) ||
        input_layout != "BNSD" ||
        num_key_value_heads != static_cast<int64_t>(key.size(1)) ||
        block_size != 128 || inner_precise != 0)
      throw std::invalid_argument(
          "unsupported NpuIncreFlashAttention configuration");
  }
  void operator()(const Tensor query, const Tensor key, const Tensor value,
                  const std::optional<Tensor> padding_mask,
                  const std::optional<Tensor> atten_mask,
                  const std::optional<Tensor> pse_shift,
                  const std::optional<std::vector<int64_t>> actual_seq_lengths,
                  const std::optional<Tensor> antiquant_scale,
                  const std::optional<Tensor> antiquant_offset,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> dequant_scale1,
                  const std::optional<Tensor> quant_scale1,
                  const std::optional<Tensor> dequant_scale2,
                  const std::optional<Tensor> quant_scale2,
                  const std::optional<Tensor> quant_offset2,
                  const std::optional<Tensor> kv_padding_size,
                  const int64_t num_heads, const double scale_value,
                  const std::string input_layout,
                  const int64_t num_key_value_heads, const int64_t block_size,
                  const int64_t inner_precise, Tensor out) const override {
    if (padding_mask || pse_shift || actual_seq_lengths || antiquant_scale ||
        antiquant_offset || dequant_scale1 || quant_scale1 || dequant_scale2 ||
        quant_scale2 || quant_offset2 || kv_padding_size ||
        num_heads != static_cast<int64_t>(query.size(1)) ||
        input_layout != "BNSD" ||
        num_key_value_heads != static_cast<int64_t>(key.size(1)) ||
        block_size != 128 || inner_precise != 0)
      throw std::invalid_argument(
          "unsupported NpuIncreFlashAttention configuration");
    (*this)(Layout(query), Layout(key), Layout(value), block_table.value(),
            atten_mask.value(), scale_value, Layout(out));
  }

  Operator(const Tensor q, const Tensor key, const Tensor value,
           const Tensor block_table, const Tensor mask, double scale,
           Tensor out)
      : NpuIncreFlashAttention(q, key, value, block_table, mask, scale, out),
        query_(CheckedView(q)),
        table_(block_table),
        mask_(mask),
        output_(CheckedView(out)) {
    const auto dtype = q.dtype();
    const auto device = q.device();
    if (q.size(1) != 1 || q.shape() != out.shape() || q.size(0) == 0 ||
        q.size(2) == 0 || key.ndim() != 4 || key.shape() != value.shape() ||
        key.size(0) == 0 || key.size(3) == 0 || key.size(1) != 128 ||
        key.size(2) == 0 || q.size(2) % key.size(2) != 0 ||
        q.size(3) != key.size(3) || block_table.ndim() != 2 ||
        block_table.size(0) != q.size(0) || block_table.size(1) == 0 ||
        block_table.size(1) > 64 ||
        mask.shape() !=
            Tensor::Shape{q.size(0), 1, 1, block_table.size(1) * key.size(1)} ||
        device.type() != Device::Type::kAscend ||
        (dtype != DataType::kBFloat16 && dtype != DataType::kFloat16) ||
        !IsOperand(key, device, dtype) || !IsOperand(value, device, dtype) ||
        !IsOperand(out, device, dtype) ||
        !IsOperand(block_table, device, DataType::kInt32) ||
        !IsOperand(mask, device, DataType::kBool)) {
      throw std::invalid_argument(
          "unsupported Ascend NpuIncreFlashAttention operands");
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor q, const Tensor key, const Tensor value,
                  const Tensor block_table, const Tensor mask, double scale,
                  Tensor out) const override {
    const auto stream = static_cast<aclrtStream>(stream_);
    const aclTensor* keys[]{ascend::BuildAclTensor(CheckedView(key))};
    const aclTensor* values[]{ascend::BuildAclTensor(CheckedView(value))};
    std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> key_list(
        aclCreateTensorList(keys, 1), aclDestroyTensorList);
    std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)> value_list(
        aclCreateTensorList(values, 1), aclDestroyTensorList);
    std::vector<int64_t> context_lengths(q.size(0), mask.size(3));
    std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> context(
        aclCreateIntArray(context_lengths.data(), context_lengths.size()),
        aclDestroyIntArray);
    if (!key_list || !value_list || !context) {
      throw std::runtime_error(
          "cannot create Ascend paged attention descriptors");
    }

    char layout[]{"BNSD"};
    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
#if __has_include("aclnnop/aclnn_fused_infer_attention_score_v5.h")
    if (q.dtype() == DataType::kBFloat16 && q.size(3) == 128 &&
        key.size(2) == 1 && q.size(2) == 8 && q.size(0) >= 8 &&
        block_table.size(1) > 16) {
      // Long single-KV-head batches benefit from the fused decoder tiling.
      // Keep the full context bound and apply the live padding mask on replay.
      // No position shift is supplied, so pseType must be zero.
      const auto status = aclnnFusedInferAttentionScoreV5GetWorkspaceSize(
          query_.get(const_cast<void*>(q.data())), key_list.get(),
          value_list.get(), nullptr, mask_.get(const_cast<void*>(mask.data())),
          nullptr, context.get(), nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, table_.get(const_cast<void*>(block_table.data())),
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, q.size(2), scale, INT32_MAX, INT32_MAX, layout,
          key.size(2), 0, 0, key.size(1), 0, false, 0, 0, 0, /*pseType=*/0,
          output_.get(out.data()), nullptr, &workspace_size, &executor);
      if (status == ACL_SUCCESS && executor != nullptr) {
        auto& arena = ascend::GetWorkspacePool().Ensure(
            stream, workspace_size, "flash_attn_paged_masked");
        ascend::CheckAcl(aclnnFusedInferAttentionScoreV5(
                             arena.buf, workspace_size, executor, stream),
                         "FusedInferAttentionScoreV5 execution");
        return;
      }
      // A toolkit may expose the API without a tiling for this device.
      // No task was submitted. Recompute the workspace for the V4 path.
      executor = nullptr;
      workspace_size = 0;
    }
#endif
    ascend::CheckAcl(
        aclnnIncreFlashAttentionV4GetWorkspaceSize(
            query_.get(const_cast<void*>(q.data())), key_list.get(),
            value_list.get(), nullptr,
            mask_.get(const_cast<void*>(mask.data())), context.get(), nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            table_.get(const_cast<void*>(block_table.data())), nullptr,
            q.size(2), scale, layout, key.size(2), key.size(1), 0,
            output_.get(out.data()), &workspace_size, &executor),
        "NpuIncreFlashAttention workspace query");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size,
                                                    "flash_attn_paged_masked");
    ascend::CheckAcl(
        aclnnIncreFlashAttentionV4(arena.buf, workspace_size, executor, stream),
        "NpuIncreFlashAttention execution");
  }

 private:
  static bool IsOperand(const Tensor tensor, const Device device,
                        DataType dtype) {
    return tensor.device() == device && tensor.dtype() == dtype &&
           tensor.IsContiguous();
  }

  static Tensor CheckedView(const Tensor tensor) {
    if (tensor.ndim() != 4 || !tensor.IsContiguous()) {
      throw std::invalid_argument(
          "Ascend paged attention requires contiguous rank-four tensors");
    }
    auto shape = Tensor::Shape{tensor.shape()};
    auto strides = Tensor::Strides{tensor.strides()};
    std::swap(shape[1], shape[2]);
    std::swap(strides[1], strides[2]);
    return Tensor{const_cast<void*>(tensor.data()), shape, tensor.dtype(),
                  tensor.device(), strides};
  }

  mutable ascend::AclTensorCache query_, table_, mask_, output_;
};

}  // namespace infini::ops

#endif
