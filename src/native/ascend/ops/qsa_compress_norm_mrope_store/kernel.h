#pragma once

#include <algorithm>
#include "base/qsa_compress_norm_mrope_store.h"
#include "native/ascend/common.h"
#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_qsa_compress_norm_mrope_store.h"
#endif

namespace infini::ops {

template <>
class Operator<QsaCompressNormMropeStore, Device::Type::kAscend> : public QsaCompressNormMropeStore {
 public:
  using QsaCompressNormMropeStore::QsaCompressNormMropeStore;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor raw_keys, const Tensor raw_positions,
                  const Tensor compressor_state_cache,
                  const Tensor compressor_state_block_table, const Tensor token_to_req,
                  const Tensor query_start_loc, const Tensor logical_positions,
                  const Tensor compressed_slots, const int64_t compress_ratio,
                  const std::optional<Tensor> rope_cache,
                  const std::optional<Tensor> source_row_map,
                  const Tensor norm_weight, const Tensor rotary_cache,
                  Tensor compressed_cache, const double norm_eps) const override {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    auto ptr = [](const Tensor& t) { return const_cast<void*>(t.data()); };
    auto stream = static_cast<aclrtStream>(stream_);
    if (!token_to_req.numel()) return;
    const auto& st = compressor_state_cache;
    const auto& table = compressor_state_block_table;
    const auto& rp = rope_cache ? *rope_cache : raw_positions;
    auto status = aclrtlaunch_qsa_compress_norm_mrope_store(
        std::min<size_t>(48, token_to_req.numel()), stream,
        ptr(raw_keys), ptr(raw_positions), ptr(st), ptr(table), ptr(token_to_req),
        ptr(query_start_loc), ptr(logical_positions), ptr(compressed_slots),
        ptr(rp), ptr(source_row_map ? *source_row_map : token_to_req),
        ptr(norm_weight), ptr(rotary_cache), ptr(compressed_cache),
        token_to_req.numel(), query_start_loc.numel() - 1, raw_keys.size(0),
        st.size(0), st.size(1), compressed_cache.numel() / 128,
        rotary_cache.size(0), raw_keys.stride(0), raw_positions.stride(0),
        raw_positions.stride(-1), st.stride(0), st.stride(1), table.stride(0),
        rp.stride(0), rp.stride(1), rp.stride(-1), rotary_cache.stride(0),
        raw_positions.element_size(), table.element_size(), token_to_req.element_size(),
        query_start_loc.element_size(), logical_positions.element_size(),
        compressed_slots.element_size(), rope_cache.has_value(),
        source_row_map ? source_row_map->element_size() : 0, norm_eps);
    if (status != ACL_SUCCESS) throw std::runtime_error("qsa_compress_norm_mrope_store launch failed");
#else
    throw std::runtime_error("qsa_compress_norm_mrope_store requires AscendC kernels");
#endif
  }
};

}  // namespace infini::ops
