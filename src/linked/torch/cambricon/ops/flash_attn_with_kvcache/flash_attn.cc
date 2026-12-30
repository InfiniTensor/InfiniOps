#include "linked/torch/cambricon/ops/flash_attn_with_kvcache/flash_attn.h"

#include <ATen/core/Generator.h>

#include <algorithm>
#include <cassert>
#include <cstdint>

#include "common/op_utils/paged_kv_cache.h"

std::vector<at::Tensor> mha_varlen_fwd(
    at::Tensor& q, at::Tensor& k, at::Tensor& v, std::optional<at::Tensor>& out,
    const at::Tensor& cu_seqlens_q, const at::Tensor& cu_seqlens_k,
    std::optional<at::Tensor>& seqused_k,
    std::optional<const at::Tensor>& leftpad_k,
    std::optional<at::Tensor>& block_table,
    std::optional<at::Tensor>& alibi_slopes, int max_seqlen_q, int max_seqlen_k,
    float dropout_p, float softmax_scale, bool zero_tensors, bool causal,
    int window_size_left, int window_size_right, float softcap,
    bool return_softmax, std::optional<at::Generator> generator);

namespace infini::ops::linked::torch::cambricon {
namespace {

namespace paged_kv_cache = ::infini::ops::paged_kv_cache;
using paged_kv_cache::ToHostInt32Vector;

at::Tensor ToDeviceIndices(const std::vector<int32_t>& values,
                           const at::Device& device) {
  auto cpu = at::from_blob(const_cast<int32_t*>(values.data()),
                           {static_cast<int64_t>(values.size())},
                           at::TensorOptions().dtype(at::kInt))
                 .clone();
  return cpu.to(device);
}

void UpdatePagedCache(const at::Tensor& cache, const at::Tensor& values,
                      const std::vector<int32_t>& block_table,
                      int64_t table_width, int64_t batch, int64_t offset) {
  const int64_t page_size = cache.size(1);
  int64_t source_offset = 0;
  while (source_offset < values.size(1)) {
    const int64_t logical_offset = offset + source_offset;
    const int64_t table_column = logical_offset / page_size;
    const int64_t page_offset = logical_offset % page_size;
    assert(table_column < table_width && "KV cache block table is too small");
    const int64_t block = block_table[batch * table_width + table_column];
    const int64_t count =
        std::min(page_size - page_offset, values.size(1) - source_offset);
    cache.select(0, block)
        .slice(0, page_offset, page_offset + count)
        .copy_(values.select(0, batch).slice(0, source_offset,
                                             source_offset + count));
    source_offset += count;
  }
}

std::vector<at::Tensor> RunDevicePagedAttention(
    at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    std::optional<const at::Tensor>& k, std::optional<const at::Tensor>& v,
    std::optional<const at::Tensor>& cache_seqlens,
    std::optional<at::Tensor>& block_table,
    std::optional<at::Tensor>& alibi_slopes, float softmax_scale, bool causal,
    int window_size_left, int window_size_right) {
  assert(cache_seqlens.has_value() && block_table.has_value());
  const int64_t batch_size = q.size(0);
  const int64_t query_length = q.size(1);
  const int64_t num_heads = q.size(2);
  const int64_t kv_heads = k_cache.size(2);
  const int64_t head_size = q.size(3);
  const int64_t page_size = k_cache.size(1);
  const int64_t table_width = block_table->size(1);
  const int64_t append_length = k.has_value() ? k->size(1) : 0;

  // Keep paging metadata on MLU. Copying it to CPU makes CNRT queue capture
  // unsupported and turns the whole attention call into Host Replay.
  auto lengths = cache_seqlens->to(at::kInt);
  auto block_ids = block_table->to(at::kInt);

  if (k.has_value()) {
    auto positions =
        lengths.view({batch_size, 1}) +
        at::arange(append_length, lengths.options()).view({1, append_length});
    auto page_columns = positions / page_size;
    auto page_offsets = positions.remainder(page_size);
    auto rows = block_ids.gather(1, page_columns) * page_size + page_offsets;
    auto flat_k =
        k_cache.view({k_cache.size(0) * page_size, kv_heads, head_size});
    auto flat_v =
        v_cache.view({v_cache.size(0) * page_size, kv_heads, head_size});
    flat_k.index_copy_(0, rows.reshape({-1}),
                       k->contiguous().view(
                           {batch_size * append_length, kv_heads, head_size}));
    flat_v.index_copy_(0, rows.reshape({-1}),
                       v->contiguous().view(
                           {batch_size * append_length, kv_heads, head_size}));
  }

  auto zero = at::zeros({1}, lengths.options());
  auto q_length_tensor = at::full({1}, query_length, lengths.options());
  auto cu_seqlens_q = at::cat({zero, q_length_tensor}, 0).contiguous();
  std::vector<at::Tensor> result_outs;
  std::vector<at::Tensor> result_lses;
  result_outs.reserve(batch_size);
  result_lses.reserve(batch_size);

  // Each request uses a fixed-capacity page buffer. Its logical length is
  // carried by a device-side cu_seqlens_k, so this loop remains capture-safe
  // for the fixed batch shape while supporting different request lengths.
  for (int64_t batch = 0; batch < batch_size; ++batch) {
    auto gather_block_ids = block_ids.select(0, batch).clamp_min(0);
    auto pages_k = k_cache.index_select(0, gather_block_ids);
    auto pages_v = v_cache.index_select(0, gather_block_ids);
    auto packed_k = pages_k.reshape({-1, kv_heads, head_size}).contiguous();
    auto packed_v = pages_v.reshape({-1, kv_heads, head_size}).contiguous();
    auto packed_q = q.select(0, batch).contiguous().view(
        {query_length, num_heads, head_size});
    auto batch_length = lengths.select(0, batch) + append_length;
    auto cu_seqlens_k = at::cat({zero, batch_length.view({1})}, 0).contiguous();
    std::optional<at::Tensor> batch_alibi_slopes;
    if (alibi_slopes.has_value()) {
      batch_alibi_slopes = alibi_slopes->dim() == 2
                               ? alibi_slopes->select(0, batch)
                               : *alibi_slopes;
    }

    std::optional<const at::Tensor> no_leftpad_k;
    std::optional<at::Tensor> no_block_table;
    std::optional<at::Tensor> packed_out;
    std::optional<at::Tensor> seqused_k;
    std::optional<at::Generator> generator;
    const auto result = ::mha_varlen_fwd(
        packed_q, packed_k, packed_v, packed_out, cu_seqlens_q, cu_seqlens_k,
        seqused_k, no_leftpad_k, no_block_table, batch_alibi_slopes,
        static_cast<int>(query_length),
        static_cast<int>(table_width * page_size), 0.0f, softmax_scale, false,
        causal, window_size_left, window_size_right, 0.0f, false, generator);
    assert(result.size() > 5 &&
           "Cambricon FlashAttention returned an incomplete result");
    result_outs.push_back(
        result[0].view({1, query_length, num_heads, head_size}));
    result_lses.push_back(result[5]
                              .view({num_heads, 1, query_length})
                              .permute({1, 0, 2})
                              .contiguous());
  }
  return {at::cat(result_outs, 0), at::cat(result_lses, 0)};
}

}  // namespace

std::vector<at::Tensor> FlashAttnKvcache::Call(
    at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    std::optional<const at::Tensor>& k, std::optional<const at::Tensor>& v,
    std::optional<const at::Tensor>& cache_seqlens,
    std::optional<const at::Tensor>& rotary_cos,
    std::optional<const at::Tensor>& rotary_sin,
    std::optional<const at::Tensor>& cache_batch_idx,
    std::optional<const at::Tensor>& cache_leftpad,
    std::optional<at::Tensor>& block_table,
    std::optional<at::Tensor>& alibi_slopes, std::optional<at::Tensor>& out,
    float softmax_scale, bool causal, int window_size_left,
    int window_size_right, float softcap, bool rotary_interleaved,
    int num_splits) {
  assert(!rotary_cos.has_value() && !rotary_sin.has_value() &&
         "Cambricon KV-cache attention does not yet support rotary tables");
  assert(!cache_leftpad.has_value() &&
         "Cambricon KV-cache attention does not yet support left padding");
  assert(softcap == 0.0f &&
         "Cambricon KV-cache attention does not support softcap");

  const int64_t batch_size = q.size(0);
  const int64_t query_length = q.size(1);
  const int64_t num_heads = q.size(2);
  const int64_t head_size = q.size(3);
  const bool paged = block_table.has_value();
  const int64_t append_length = k.has_value() ? k->size(1) : 0;
  assert(!k.has_value() || cache_seqlens.has_value());
  assert(!paged || !cache_batch_idx.has_value());

  if (paged && cache_seqlens.has_value()) {
    return RunDevicePagedAttention(q, k_cache, v_cache, k, v, cache_seqlens,
                                   block_table, alibi_slopes, softmax_scale,
                                   causal, window_size_left, window_size_right);
  }

  std::vector<int32_t> lengths(
      batch_size, static_cast<int32_t>(paged ? 0 : k_cache.size(1)));
  if (cache_seqlens.has_value()) {
    lengths = ToHostInt32Vector(*cache_seqlens);
  }
  std::vector<int32_t> cache_rows(batch_size);
  for (int64_t i = 0; i < batch_size; ++i) {
    cache_rows[i] = static_cast<int32_t>(i);
  }
  if (cache_batch_idx.has_value()) {
    cache_rows = ToHostInt32Vector(*cache_batch_idx);
  }

  std::vector<int32_t> host_block_table;
  int64_t table_width = 0;
  if (paged) {
    host_block_table = ToHostInt32Vector(*block_table);
    table_width = block_table->size(1);
  }

  if (k.has_value()) {
    for (int64_t batch = 0; batch < batch_size; ++batch) {
      if (paged) {
        UpdatePagedCache(k_cache, *k, host_block_table, table_width, batch,
                         lengths[batch]);
        UpdatePagedCache(v_cache, *v, host_block_table, table_width, batch,
                         lengths[batch]);
      } else {
        const int64_t row = cache_rows[batch];
        k_cache.select(0, row)
            .slice(0, lengths[batch], lengths[batch] + append_length)
            .copy_(k->select(0, batch));
        v_cache.select(0, row)
            .slice(0, lengths[batch], lengths[batch] + append_length)
            .copy_(v->select(0, batch));
      }
    }
  }

  std::vector<at::Tensor> packed_k;
  std::vector<at::Tensor> packed_v;
  std::vector<int32_t> cu_seqlens_q{0};
  std::vector<int32_t> cu_seqlens_k{0};
  int64_t max_key_length = 0;
  packed_k.reserve(batch_size);
  packed_v.reserve(batch_size);
  for (int64_t batch = 0; batch < batch_size; ++batch) {
    const int64_t length = lengths[batch] + append_length;
    assert(length > 0 && "KV-cache attention requires a non-empty cache");
    max_key_length = std::max(max_key_length, length);
    cu_seqlens_q.push_back(cu_seqlens_q.back() + query_length);
    cu_seqlens_k.push_back(cu_seqlens_k.back() + length);
    if (paged) {
      packed_k.push_back(paged_kv_cache::GatherSequence(
          k_cache, host_block_table, table_width, batch, length));
      packed_v.push_back(paged_kv_cache::GatherSequence(
          v_cache, host_block_table, table_width, batch, length));
    } else {
      const int64_t row = cache_rows[batch];
      packed_k.push_back(k_cache.select(0, row).slice(0, 0, length));
      packed_v.push_back(v_cache.select(0, row).slice(0, 0, length));
    }
  }

  auto packed_q =
      q.contiguous().view({batch_size * query_length, num_heads, head_size});
  auto at_cu_seqlens_q = ToDeviceIndices(cu_seqlens_q, q.device());
  auto at_cu_seqlens_k = ToDeviceIndices(cu_seqlens_k, q.device());
  auto at_packed_k = at::cat(packed_k, 0).contiguous();
  auto at_packed_v = at::cat(packed_v, 0).contiguous();
  std::optional<at::Tensor> packed_out;
  std::optional<at::Tensor> seqused_k;
  std::optional<at::Generator> generator;
  std::optional<const at::Tensor> leftpad_k;
  std::optional<at::Tensor> no_block_table;
  const auto result = ::mha_varlen_fwd(
      packed_q, at_packed_k, at_packed_v, packed_out, at_cu_seqlens_q,
      at_cu_seqlens_k, seqused_k, leftpad_k, no_block_table, alibi_slopes,
      static_cast<int>(query_length), static_cast<int>(max_key_length), 0.0f,
      softmax_scale, false, causal, window_size_left, window_size_right, 0.0f,
      false, generator);
  assert(!result.empty() && "Cambricon FlashAttention returned no output");

  auto result_out = result[0].view(q.sizes());
  (void)out;
  (void)rotary_interleaved;
  (void)num_splits;
  return {result_out};
}
}  //  namespace infini::ops::linked::torch::cambricon

namespace infini::ops::linked::torch {

template class TorchFlashAttnWithKvcache<
    ::infini::ops::linked::torch::cambricon::FlashAttnKvcache>;

}  // namespace infini::ops::linked::torch
