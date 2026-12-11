#pragma once

#include <infini/ops/contracts/attention_with_kv_cache.h>

#include <cmath>
#include <limits>

namespace infini::ops::hygon {
inline Support qualify_linked_kv_attention(const contracts::FlashAttnWithKvcache::Args &args,
                                           const contracts::FlashAttnWithKvcache::Attrs &attrs) {
  constexpr auto integer_max = std::numeric_limits<int>::max();
  if (attrs.num_splits > integer_max || attrs.window_size[0] > integer_max ||
      attrs.window_size[1] > integer_max || attrs.softcap > std::numeric_limits<float>::max() ||
      (attrs.softmax_scale && std::abs(*attrs.softmax_scale) > std::numeric_limits<float>::max()))
    return Support::No("Hygon linked KV Attention launcher argument is out of range");

  // Contract validation has already checked paired arguments, dimensions,
  // precision agreement, and the public layout and alias rules.
  const auto type = args.q.dtype();
  if ((type != DataType::kFloat16 && type != DataType::kBFloat16) || args.q.size(-1) > 256 ||
      (args.rotary_cos && args.rotary_cos->size(1) % 8) ||
      (args.block_table && args.k_cache.size(1) % 256))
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
} // namespace infini::ops::hygon
