#pragma once
#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include <infini/ops/contracts/flash_attn_varlen_backward.h>
namespace infini::ops::ascend::bsh::training {
bool supports(const Context &, const contracts::FlashAttnVarlenFunc::Args &,
              const contracts::FlashAttnVarlenFunc::Attrs &);
void submit(const Context &, const contracts::FlashAttnVarlenFunc::Args &,
            const contracts::FlashAttnVarlenFunc::Attrs &);
void register_backward(sdk::Registry &);
}
