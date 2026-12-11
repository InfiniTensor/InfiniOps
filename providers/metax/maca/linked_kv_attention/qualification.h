#pragma once

#include <infini/ops/contracts/attention_with_kv_cache.h>

#include "../linked_torch/qualification.h"

namespace infini::ops::metax {
inline Support qualify_linked_kv_attention(const contracts::FlashAttnWithKvcache::Args &args,
                                           const contracts::FlashAttnWithKvcache::Attrs &attrs) {
  if (!linked_torch::fits_attention_abi(attrs) || attrs.num_splits > std::numeric_limits<int>::max() ||
      attrs.softcap > std::numeric_limits<float>::max())
    return Support::No("MetaX linked KV Attention launcher integer/scale exceeds its qualified domain");

  // Common shapes, device and alias checks belong to the public contract.
  const auto dtype = args.q.dtype();
  if ((dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) || args.q.size(-1) > 256 ||
      (args.rotary_cos && args.rotary_cos->size(1) % 8) ||
      (args.block_table && args.k_cache.size(1) % linked_torch::attention_page_alignment))
    return Support::No("provider rejected metadata");
  for (const auto *tensor : {&args.q, &args.k_cache, &args.v_cache, &args.out,
                            args.k ? &*args.k : nullptr, args.v ? &*args.v : nullptr})
    if (tensor && tensor->stride(-1) != 1)
      return Support::No("provider rejected metadata");
  for (const auto *tensor : {&args.cache_seqlens, &args.cache_batch_idx, &args.cache_leftpad,
                            &args.block_table, &args.alibi_slopes})
    if (*tensor && !(*tensor)->IsContiguous())
      return Support::No("provider rejected metadata");
  return Support::Yes();
}
} // namespace infini::ops::metax
