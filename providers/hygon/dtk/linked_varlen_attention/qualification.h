#pragma once

#include <infini/ops/contracts/flash_attn_varlen_func.h>

#include <cmath>
#include <limits>

namespace infini::ops::hygon {
inline constexpr std::size_t linked_varlen_page_size = 64;

inline Support qualify_linked_varlen_attention(const contracts::FlashAttnVarlenFunc::Args &args,
                                               const contracts::FlashAttnVarlenFunc::Attrs &attrs) {
  constexpr auto integer_max = std::numeric_limits<int>::max();
  if (args.alibi_slopes || args.softmax_lse)
    return Support::No("Hygon linked varlen Attention does not qualify ALiBi or LSE");
  if (args.block_table) {
    const auto block_size = args.k.size(1);
    if (block_size == 0 || block_size % linked_varlen_page_size != 0)
      return Support::No("Hygon linked varlen Attention requires page sizes divisible by 64");
    const auto pages_per_block = block_size / linked_varlen_page_size;
    if (args.k.size(0) > integer_max / pages_per_block)
      return Support::No("Hygon linked varlen Attention page remapping exceeds int32");
  }
  if (attrs.max_seqlen_q > integer_max || attrs.max_seqlen_k > integer_max ||
      attrs.window_size[0] > integer_max || attrs.window_size[1] > integer_max ||
      (attrs.softmax_scale && std::abs(*attrs.softmax_scale) > std::numeric_limits<float>::max()))
    return Support::No("Hygon linked varlen Attention launcher argument is out of range");
  return Support::Yes();
}
} // namespace infini::ops::hygon
