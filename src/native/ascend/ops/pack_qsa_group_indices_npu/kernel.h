#pragma once

#include <algorithm>
#include "base/pack_qsa_group_indices_npu.h"
#include "native/ascend/common.h"
#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_pack_qsa_group_indices_npu.h"
#endif

namespace infini::ops {

template <>
class Operator<PackQsaGroupIndicesNpu, Device::Type::kAscend> : public PackQsaGroupIndicesNpu {
 public:
  using PackQsaGroupIndicesNpu::PackQsaGroupIndicesNpu;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor block_indices, const Tensor query_positions,
                  const Tensor sequence_lengths, const Tensor token_to_req,
                  const int64_t compress_ratio, const int64_t token_topk, Tensor out,
                  const std::optional<Tensor> key, const std::optional<Tensor> value,
                  std::optional<Tensor> key_cache, std::optional<Tensor> value_cache,
                  const std::optional<Tensor> slot_mapping,
                  const std::optional<Tensor> source_row_map) const override {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    auto ptr = [](const Tensor& t) { return const_cast<void*>(t.data()); };
    auto stream = static_cast<aclrtStream>(stream_);
    const int64_t stores = slot_mapping ? slot_mapping->numel() : 0;
    const int64_t rows = block_indices.size(0);
    if (!rows && !stores) return;
    auto arg = [&](const std::optional<Tensor>& t) { return ptr(t ? *t : out); };
    auto status = aclrtlaunch_pack_qsa_group_indices_npu(
        std::min<int64_t>(48, (std::max(rows, stores) + 15) / 16), stream,
        ptr(block_indices), ptr(query_positions), ptr(sequence_lengths),
        ptr(token_to_req), ptr(out), arg(key), arg(value), arg(key_cache),
        arg(value_cache), arg(slot_mapping), arg(source_row_map),
        rows, sequence_lengths.numel(), compress_ratio, block_indices.size(1),
        block_indices.strides()[0], block_indices.strides()[1],
        query_positions.element_size(), sequence_lengths.element_size(),
        token_to_req.element_size(), stores, key ? key->size(0) : 0,
        key_cache ? key_cache->size(0) * key_cache->size(1) : 0,
        key_cache ? key_cache->size(3) : 0, key ? key->stride(0) : 0,
        value ? value->stride(0) : 0, slot_mapping ? slot_mapping->element_size() : 0,
        source_row_map ? source_row_map->element_size() : 0);
    if (status != ACL_SUCCESS) throw std::runtime_error("pack_qsa_group_indices_npu launch failed");
#else
    throw std::runtime_error("pack_qsa_group_indices_npu requires AscendC kernels");
#endif
  }
};

}  // namespace infini::ops
