#pragma once
#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include <infini/ops/contracts/flash_attn_varlen_backward.h>
namespace infini::ops::ascend::bsh::training {
inline bool requested(const contracts::FlashAttnVarlenFunc::Args &args) {
#ifdef INFINIOPS_ASCEND_VARLEN_D72
  // V3 BSH requires a multiple of 16. Use the same packed kernel for
  // inference and training so enabling autograd only adds LSE export.
  if (args.q.size(2) == 72)
    return true;
#endif
  return args.softmax_lse.has_value();
}
bool supports(const Context &, const contracts::FlashAttnVarlenFunc::Args &,
              const contracts::FlashAttnVarlenFunc::Attrs &);
void submit(const Context &, const contracts::FlashAttnVarlenFunc::Args &,
            const contracts::FlashAttnVarlenFunc::Attrs &);
void register_backward(sdk::Registry &);
}
