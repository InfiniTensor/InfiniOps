#pragma once

#include <infini/ops/contracts/flash_attn_varlen_func.h>

#include "../linked_torch/qualification.h"

namespace infini::ops::metax {
inline Support qualify_linked_varlen_attention(const contracts::FlashAttnVarlenFunc::Args &args,
                                               const contracts::FlashAttnVarlenFunc::Attrs &attrs) {
  constexpr auto integer_max = std::numeric_limits<int>::max();
  if (args.softmax_lse || !linked_torch::fits_attention_abi(attrs) ||
      attrs.max_seqlen_q > integer_max || attrs.max_seqlen_k > integer_max)
    return Support::No("MetaX linked varlen output or launcher integer/scale exceeds its qualified domain");

  const auto dtype = args.q.dtype();
  if ((dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) ||
      args.q.size(-1) > 256 || args.q.size(-1) % 8 ||
      !args.cu_seqlens_q.IsContiguous() || !args.cu_seqlens_k.IsContiguous() ||
      (args.alibi_slopes && !args.alibi_slopes->IsContiguous()) ||
      (args.block_table && (!args.block_table->IsContiguous() ||
                            args.k.size(1) % linked_torch::attention_page_alignment)))
    return Support::No("provider rejected metadata");
  for (const auto *tensor : {&args.q, &args.k, &args.v, &args.out})
    if (tensor->stride(-1) != 1)
      return Support::No("provider rejected metadata");
  return Support::Yes();
}
} // namespace infini::ops::metax
