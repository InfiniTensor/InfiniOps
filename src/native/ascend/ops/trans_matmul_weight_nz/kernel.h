#ifndef INFINI_OPS_ASCEND_TRANS_MATMUL_WEIGHT_NZ_KERNEL_H_
#define INFINI_OPS_ASCEND_TRANS_MATMUL_WEIGHT_NZ_KERNEL_H_

#include <cstdint>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_copy.h"
#include "aclnnop/aclnn_trans_matmul_weight.h"
#include "base/trans_matmul_weight_nz.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {
namespace ascend_trans_matmul_weight_nz_detail {

inline aclTensor* MakeTensor(const Tensor& tensor) {
  std::vector<int64_t> shape(tensor.shape().begin(), tensor.shape().end());
  std::vector<int64_t> strides(tensor.strides().begin(),
                               tensor.strides().end());
  std::vector<int64_t> storage{static_cast<int64_t>(tensor.numel())};
  return aclCreateTensor(shape.data(), static_cast<int64_t>(shape.size()),
                         ascend::ToAclDtype(tensor.dtype()), strides.data(), 0,
                         ACL_FORMAT_ND, storage.data(),
                         static_cast<int64_t>(storage.size()),
                         const_cast<void*>(tensor.data()));
}

}  // namespace ascend_trans_matmul_weight_nz_detail

// Short-term C++-only operator; migrate to the general transpose-matmul path
// after TensorView models NZ as a distinct distribution.
template <>
class Operator<TransMatmulWeightNz, Device::Type::kAscend>
    : public TransMatmulWeightNz {
 public:
  Operator(const Tensor input, Tensor output)
      : TransMatmulWeightNz(input, output) {}

  void operator()(const Tensor input, Tensor output) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    if (input.dtype() == DataType::kInt8) {
      // Interpret the ND bank as a strided tile view. Copy directly into
      // the final physical order on the caller's stream.
      const auto k = static_cast<int64_t>(input.size(1));
      const auto n = static_cast<int64_t>(input.size(2));
      const auto tile_k = static_cast<int64_t>(output.size(3));
      const auto tile_n = static_cast<int64_t>(output.size(4));
      Tensor tiled{const_cast<void*>(input.data()),
                   output.shape(),
                   input.dtype(),
                   input.device(),
                   Tensor::Strides{k * n, tile_n, tile_k * n, n, 1}};
      auto src = ascend::OwnAclTensor(
          ascend_trans_matmul_weight_nz_detail::MakeTensor(tiled));
      auto dst = ascend::OwnAclTensor(
          ascend_trans_matmul_weight_nz_detail::MakeTensor(output));
      uint64_t size = 0;
      aclOpExecutor* executor = nullptr;
      ascend::CheckAcl(aclnnInplaceCopyGetWorkspaceSize(dst.get(), src.get(),
                                                        &size, &executor),
                       "INT8 expert packing workspace");
      auto& arena = ascend::GetWorkspacePool().Ensure(stream, size);
      ascend::CheckAcl(aclnnInplaceCopy(arena.buf, size, executor, stream),
                       "INT8 expert packing");
      return;
    }
    const auto bytes = input.numel() * kDataTypeToSize.at(input.dtype());
    ascend::CheckAcl(aclrtMemcpyAsync(output.data(), bytes, input.data(), bytes,
                                      ACL_MEMCPY_DEVICE_TO_DEVICE, stream),
                     "TransMatmulWeightNz source copy");

    auto weight = ascend::OwnAclTensor(
        ascend_trans_matmul_weight_nz_detail::MakeTensor(output));
    uint64_t workspace_size = 0;
    aclOpExecutor* executor = nullptr;
    ascend::CheckAcl(aclnnTransMatmulWeightGetWorkspaceSize(
                         weight.get(), &workspace_size, &executor),
                     "TransMatmulWeightNz workspace query");

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size);
    ascend::CheckAcl(
        aclnnTransMatmulWeight(arena.buf, workspace_size, executor, stream),
        "TransMatmulWeightNz execution");
  }
};

}  // namespace infini::ops

#endif
