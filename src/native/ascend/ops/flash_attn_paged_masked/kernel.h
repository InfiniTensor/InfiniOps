#ifndef INFINI_OPS_ASCEND_FLASH_ATTN_PAGED_MASKED_KERNEL_H_
#define INFINI_OPS_ASCEND_FLASH_ATTN_PAGED_MASKED_KERNEL_H_

#include <memory>
#include <stdexcept>
#include <vector>

#include "aclnnop/aclnn_incre_flash_attention_v4.h"
#include "base/flash_attn_paged_masked.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"

namespace infini::ops {

template <>
class Operator<FlashAttnPagedMasked, Device::Type::kAscend, 0>
    : public FlashAttnPagedMasked {
 public:
  Operator(const Tensor q, const Tensor key, const Tensor value,
           const Tensor block_table, const Tensor mask, double scale, Tensor out)
      : FlashAttnPagedMasked(q, key, value, block_table, mask, scale, out),
        query_(CheckedView(q)), table_(block_table), mask_(mask),
        output_(CheckedView(out)) {
    const auto dtype = q.dtype();
    const auto device = q.device();
    if (q.size(1) != 1 || q.shape() != out.shape() ||
        q.size(0) == 0 || q.size(2) == 0 ||
        key.ndim() != 4 || key.shape() != value.shape() ||
        key.size(1) != 128 || key.size(2) == 0 ||
        q.size(2) % key.size(2) != 0 || q.size(3) != key.size(3) ||
        block_table.ndim() != 2 || block_table.size(0) != q.size(0) ||
        block_table.size(1) == 0 || block_table.size(1) > 64 ||
        mask.shape() != Tensor::Shape{q.size(0), 1, 1, block_table.size(1) * key.size(1)} ||
        device.type() != Device::Type::kAscend ||
        (dtype != DataType::kBFloat16 && dtype != DataType::kFloat16) ||
        !IsOperand(key, device, dtype) || !IsOperand(value, device, dtype) ||
        !IsOperand(out, device, dtype) ||
        !IsOperand(block_table, device, DataType::kInt32) ||
        !IsOperand(mask, device, DataType::kBool)) {
      throw std::invalid_argument("unsupported Ascend FlashAttnPagedMasked operands");
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor q, const Tensor key, const Tensor value,
                  const Tensor block_table, const Tensor mask,
                  double scale, Tensor out) const override {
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
      throw std::runtime_error("cannot create Ascend paged attention descriptors");
    }

    char layout[]{"BNSD"};
    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
    ascend::CheckAcl(aclnnIncreFlashAttentionV4GetWorkspaceSize(
        query_.get(const_cast<void*>(q.data())), key_list.get(), value_list.get(),
        nullptr, mask_.get(const_cast<void*>(mask.data())), context.get(),
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        table_.get(const_cast<void*>(block_table.data())), nullptr, q.size(2),
        scale, layout, key.size(2), key.size(1), 0, output_.get(out.data()),
        &workspace_size, &executor), "FlashAttnPagedMasked workspace query");
    auto& arena = ascend::GetWorkspacePool().Ensure(
        stream, workspace_size, "flash_attn_paged_masked");
    ascend::CheckAcl(aclnnIncreFlashAttentionV4(
        arena.buf, workspace_size, executor, stream), "FlashAttnPagedMasked execution");
  }

 private:
  static bool IsOperand(const Tensor tensor, const Device device, DataType dtype) {
    return tensor.device() == device && tensor.dtype() == dtype && tensor.IsContiguous();
  }

  static Tensor CheckedView(const Tensor tensor) {
    if (tensor.ndim() != 4 || !tensor.IsContiguous()) {
      throw std::invalid_argument("Ascend paged attention requires contiguous rank-four tensors");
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
