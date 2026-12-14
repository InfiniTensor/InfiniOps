#ifndef INFINI_OPS_BASE_PLE_HISTORY_UPDATE_H_
#define INFINI_OPS_BASE_PLE_HISTORY_UPDATE_H_

#include <cassert>
#include <cstddef>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// history[final_indices[request]] becomes the last `width` tokens of
// (history[init_indices[request]] ++ ids[request * sequence ...]), where
// `width` is the trailing dimension of the history pool. init == final is the
// in-place case and is well defined.
class PleHistoryUpdate : public Operator<PleHistoryUpdate> {
 public:
  PleHistoryUpdate(Tensor history, const Tensor ids, const Tensor init_indices,
                   const Tensor final_indices, int64_t sequence) {
    assert(history.ndim() == 2 && history.dtype() == DataType::kInt64);
    assert(ids.ndim() == 1 && ids.dtype() == DataType::kInt64 && sequence > 0);
    assert((init_indices.dtype() == DataType::kInt32 ||
            init_indices.dtype() == DataType::kInt64) &&
           init_indices.dtype() == final_indices.dtype() &&
           init_indices.ndim() == 1 && final_indices.ndim() == 1 &&
           init_indices.numel() == final_indices.numel() &&
           static_cast<int64_t>(init_indices.numel()) * sequence ==
               static_cast<int64_t>(ids.numel()));
    for (const auto& tensor : {history, ids, init_indices, final_indices}) {
      assert(tensor.device() == history.device() && tensor.IsContiguous());
    }
  }

  virtual void operator()(Tensor history, const Tensor ids,
                          const Tensor init_indices, const Tensor final_indices,
                          int64_t sequence) const = 0;
};

}  // namespace infini::ops
#endif
