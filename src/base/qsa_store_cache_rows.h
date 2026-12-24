#ifndef INFINI_OPS_BASE_QSA_STORE_CACHE_ROWS_H_
#define INFINI_OPS_BASE_QSA_STORE_CACHE_ROWS_H_

#include <climits>
#include <cstdint>
#include <stdexcept>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

class QsaStoreCacheRows : public Operator<QsaStoreCacheRows> {
 public:
  QsaStoreCacheRows(Tensor cache, const Tensor slot_mapping,
                    const Tensor rows) {
    if (cache.ndim() != 4 || cache.size(2) != 1 || !cache.numel() ||
        (rows.ndim() != 2 && rows.ndim() != 3) ||
        (rows.ndim() == 3 && rows.size(1) != 1) ||
        rows.size(0) != slot_mapping.numel() ||
        rows.size(-1) != cache.size(3) || rows.device() != cache.device() ||
        slot_mapping.device() != cache.device() ||
        !slot_mapping.IsContiguous() || rows.dtype() != cache.dtype() ||
        (slot_mapping.dtype() != DataType::kInt32 &&
         slot_mapping.dtype() != DataType::kInt64))
      throw std::invalid_argument(
          "qsa_store_cache_rows: invalid cache, slots or rows");
  }

  virtual void operator()(Tensor cache, const Tensor slot_mapping,
                          const Tensor rows) const = 0;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_QSA_STORE_CACHE_ROWS_H_
