#pragma once

#include <algorithm>
#include "base/qsa_store_key_position_rows.h"
#include "native/ascend/common.h"
#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_qsa_store_key_position_rows.h"
#endif

namespace infini::ops {

template <>
class Operator<QsaStoreKeyPositionRows, Device::Type::kAscend> : public QsaStoreKeyPositionRows {
 public:
  using QsaStoreKeyPositionRows::QsaStoreKeyPositionRows;

  bool capture_safe() const override { return true; }

  void operator()(Tensor key_cache, Tensor position_cache,
                  const Tensor slot_mapping, const Tensor key_rows,
                  const Tensor position_rows, const std::optional<Tensor> source_row_map) const override {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    auto ptr = [](const Tensor& t) { return const_cast<void*>(t.data()); };
    auto stream = static_cast<aclrtStream>(stream_);
    if (!slot_mapping.numel()) return;
    const auto& map = source_row_map.value_or(slot_mapping);
    auto status = aclrtlaunch_qsa_store_key_position_rows(
        1, stream, ptr(key_cache), ptr(position_cache), ptr(slot_mapping),
        ptr(key_rows), ptr(position_rows), ptr(map), slot_mapping.numel(),
        key_rows.size(0), key_cache.size(0) * key_cache.size(1), key_cache.size(3),
        key_rows.strides()[0], key_rows.strides()[key_rows.ndim() - 1],
        position_rows.strides()[0], position_rows.strides()[position_rows.ndim() - 1],
        slot_mapping.strides()[0], map.strides()[0], position_cache.element_size(),
        position_rows.element_size(), slot_mapping.element_size(),
        source_row_map ? map.element_size() : 0);
    if (status != ACL_SUCCESS) throw std::runtime_error("qsa_store_key_position_rows launch failed");
#else
    throw std::runtime_error("qsa_store_key_position_rows requires AscendC kernels");
#endif
  }
};

}  // namespace infini::ops
