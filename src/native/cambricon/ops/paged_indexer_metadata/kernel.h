#pragma once

#include "base/paged_indexer_metadata.h"
#include "native/cambricon/ops/masked_indexer_select_paged_kv/kernel.h"

namespace infini::ops {

template <>
class Operator<PagedIndexerMetadata, Device::Type::kCambricon>
    : public PagedIndexerMetadata {
 public:
  bool capture_safe() const override { return true; }
  static bool supports(const Tensor positions, Tensor logical, Tensor context) {
    if (positions.device().type() != Device::Type::kCambricon ||
        positions.device().index() < 0)
      return false;
    for (const auto& t : {positions, logical, context})
      if (t.device() != positions.device() || !t.IsContiguous() || !t.data() ||
          !t.numel())
        return false;
    return positions.ndim() == 1 &&
           (positions.dtype() == DataType::kInt64 ||
            positions.dtype() == DataType::kInt32) &&
           logical.ndim() == 2 && logical.size(0) == positions.size(0) &&
           logical.size(1) <= INT_MAX / 256 &&
           logical.dtype() == DataType::kInt32 &&
           context.dtype() == DataType::kInt32 &&
           context.shape() == positions.shape();
  }
  Operator(const Tensor positions, Tensor logical, Tensor context)
      : PagedIndexerMetadata(positions, logical, context),
        device_(positions.device()) {
    cnrt_utils::GetLaunchConfig(device_, &cores_, &clusters_);
  }
  void operator()(const Tensor positions, Tensor logical,
                  Tensor context) const override {
    if (positions.device() != device_ || !supports(positions, logical, context))
      throw std::invalid_argument("Invalid paged indexer metadata");
    CambriconIndexerMetadata(static_cast<cnrtQueue_t>(stream_), cores_,
                             clusters_, positions, logical.size(1),
                             static_cast<int32_t*>(logical.data()),
                             static_cast<int32_t*>(context.data()));
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};

}  // namespace infini::ops
