#ifndef INFINI_OPS_BASE_PLE_HISTORY_UPDATE_H_
#define INFINI_OPS_BASE_PLE_HISTORY_UPDATE_H_

#include <cstddef>
#include <limits>
#include <stdexcept>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// history[final_indices[request]] becomes the last `width` tokens of
// (history[init_indices[request]] ++ ids[request * sequence ...]), where
// `width` is the trailing dimension of the history pool. init == final is the
// in-place case and is well defined.
// Slot indices must be in range. Each destination belongs to one request
// and must not alias another request's source. Keep buffers alive and
// addresses fixed on graph replay. Update indices in stream order.
class PleHistoryUpdate : public Operator<PleHistoryUpdate> {
 public:
  PleHistoryUpdate(Tensor history, const Tensor ids, const Tensor init_indices,
                   const Tensor final_indices, int64_t sequence) {
    if (!(history.ndim() == 2 && history.dtype() == DataType::kInt64))
      throw std::invalid_argument("ple_history_update: invalid history");
    if (!(ids.ndim() == 1 && ids.dtype() == DataType::kInt64 && sequence > 0))
      throw std::invalid_argument("ple_history_update: invalid ids");
    if (!((init_indices.dtype() == DataType::kInt32 ||
           init_indices.dtype() == DataType::kInt64) &&
          init_indices.dtype() == final_indices.dtype() &&
          init_indices.ndim() == 1 && final_indices.ndim() == 1 &&
          init_indices.numel() == final_indices.numel() &&
          ids.numel() % sequence == 0 &&
          init_indices.numel() == ids.numel() / sequence))
      throw std::invalid_argument("ple_history_update: invalid index tensors");
    for (const auto& tensor : {history, ids, init_indices, final_indices}) {
      if (!(tensor.device() == history.device() && tensor.IsContiguous()))
        throw std::invalid_argument("ple_history_update: invalid tensor");
    }
  }

  virtual void operator()(Tensor history, const Tensor ids,
                          const Tensor init_indices, const Tensor final_indices,
                          int64_t sequence) const = 0;
};

}  // namespace infini::ops
#endif
