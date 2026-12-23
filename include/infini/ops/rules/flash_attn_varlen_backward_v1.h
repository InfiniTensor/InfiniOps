#pragma once

#include <infini/ops/rules/flash_attn_varlen_func_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support flash_attn_varlen_backward(const Context &ctx, const Args &a, const Attrs &at,
                                   bool storage, bool) {
  static_assert(Version == 1);
  // Use the same packed offsets, grouping, output and FP32 LSE as forward.
  struct Primal {
    const Tensor &q, &k, &v, &cu_seqlens_q, &cu_seqlens_k, &out;
    std::optional<Tensor> softmax_lse, block_table, alibi_slopes;
  };
  const Primal primal{a.q, a.k, a.v, a.cu_seqlens_q, a.cu_seqlens_k, a.out,
                      a.softmax_lse, std::nullopt, std::nullopt};
  auto valid = flash_attn_varlen_func<1>(ctx, primal, at, storage, false);
  if (!valid) return valid;
  // Each packed tensor must fit batch * max_seqlen, without multiplying
  // user-controlled bounds. Forward already checked positive lengths and batch.
  const auto batch = a.cu_seqlens_q.size(0) - 1;
  if ((a.q.size(0) - 1) / batch >= static_cast<std::uint64_t>(at.max_seqlen_q) ||
      (a.k.size(0) - 1) / batch >= static_cast<std::uint64_t>(at.max_seqlen_k))
    return Support::No("packed attention token counts exceed the batch length bounds");
  auto like = [](const Tensor &grad, const Tensor &t) {
    return grad.shape() == t.shape() && grad.dtype() == t.dtype();
  };
  if (!like(a.grad_out, a.out) || !like(a.dq, a.q) || !like(a.dk, a.k) || !like(a.dv, a.v))
    return Support::No("packed attention gradients must match primal shapes and types");
  const Tensor *reads[] = {&a.q, &a.k, &a.v, &a.cu_seqlens_q, &a.cu_seqlens_k,
                           &a.out, &a.softmax_lse, &a.grad_out};
  const Tensor *writes[] = {&a.dq, &a.dk, &a.dv};
  for (const auto *x : reads)
    if (x->device() != ctx.device) return Support::No("packed attention input device mismatch");
  if (!(valid = stateful_detail::view(a.grad_out, false, storage))) return valid;
  for (const auto *y : writes) {
    if (y->device() != ctx.device) return Support::No("packed attention output device mismatch");
    if (!(valid = stateful_detail::view(*y, true, storage))) return valid;
    for (const auto *x : reads)
      if (!(valid = stateful_detail::relationship(*x, *y, storage))) return valid;
    for (const auto *z : writes) {
      if (y == z) break;
      if (!(valid = stateful_detail::relationship(*z, *y, storage))) return valid;
    }
  }
  return Support::Yes();
}
} // namespace infini::ops::rules
