#pragma once
#include <climits>
#include <optional>
#include <stdexcept>

#include "operator.h"
namespace infini::ops {
class SparseGatherMap : public Operator<SparseGatherMap> {
 public:
  SparseGatherMap(const Tensor local, const Tensor selected, const Tensor pages,
                  const Tensor requests, const Tensor lengths,
                  int64_t page_size, int64_t pool_size, int64_t local_rows,
                  Tensor physical, Tensor joint) {
    if (local.ndim() != 3 || local.size(1) != 1 || selected.ndim() != 2 ||
        selected.size(0) != local.size(0) || pages.ndim() != 2 ||
        requests.ndim() != 1 || requests.size(0) != local.size(0) ||
        lengths.shape() != requests.shape() || physical.ndim() != 1 ||
        physical.numel() != selected.numel() || joint.ndim() != 3 ||
        joint.size(0) != local.size(0) || joint.size(1) != 1 ||
        joint.size(2) != local.size(2) + selected.size(1) || page_size <= 0 ||
        page_size > INT_MAX || pool_size <= 0 || pool_size > INT_MAX ||
        local_rows < 0 || local_rows > INT_MAX ||
        selected.numel() > INT_MAX - local_rows)
      throw std::invalid_argument(
          "SparseGatherMap expects window [T,1,W], selections [T,K], pages "
          "[B,P], metadata [T], physical [T*K], joint [T,1,W+K]");
    for (const auto& t :
         {local, selected, pages, requests, lengths, physical, joint}) {
      if (t.dtype() != DataType::kInt32 || !t.IsContiguous() ||
          t.device() != local.device())
        throw std::invalid_argument(
            "SparseGatherMap requires contiguous int32 tensors on one device");
      for (auto n : t.shape())
        if (n > INT_MAX) throw std::invalid_argument("sparse index overflow");
    }
  }
  virtual void operator()(const Tensor local, const Tensor selected,
                          const Tensor pages, const Tensor requests,
                          const Tensor lengths, int64_t page_size,
                          int64_t pool_size, int64_t local_rows,
                          Tensor physical, Tensor joint) const = 0;
};
}  // namespace infini::ops
