#pragma once
#include <infini/ops/rules/stateful_views_v1.h>
#include <cmath>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support flash_attn_varlen_func(const Context &, const Args &args, const Attrs &attrs,
                              bool require_storage, bool) {
  static_assert(Version == 1, "unsupported variable-length attention rule version");
  const auto &q = args.q, &k = args.k, &v = args.v, &out = args.out;
  const bool paged = args.block_table.has_value();
  if (q.ndim() != 3 || k.ndim() != (paged ? 4 : 3) || v.shape() != k.shape() ||
      out.shape() != q.shape() || args.cu_seqlens_q.ndim() != 1 ||
      args.cu_seqlens_k.shape() != args.cu_seqlens_q.shape() ||
      args.cu_seqlens_q.size(0) < 2)
    return Support::No("varlen attention requires packed queries, matching KV and cumulative-length vectors");
  const auto heads = q.size(1), kv_heads = k.size(k.ndim() - 2), dim = q.size(2),
             batch = args.cu_seqlens_q.size(0) - 1;
  if (!heads || !kv_heads || heads % kv_heads || !dim || dim != k.size(k.ndim() - 1) ||
      attrs.max_seqlen_q <= 0 || attrs.max_seqlen_k <= 0 ||
      std::uint64_t(attrs.max_seqlen_q) > q.size(0) ||
      attrs.window_size.size() != 2 || attrs.window_size[0] < -1 || attrs.window_size[1] < -1 ||
      (attrs.softmax_scale && !std::isfinite(*attrs.softmax_scale)))
    return Support::No("varlen attention head grouping, positive sequence bounds, scale or window is invalid");
  const auto dtype = q.dtype();
  if ((dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 && dtype != DataType::kFloat32) ||
      k.dtype() != dtype || v.dtype() != dtype || out.dtype() != dtype ||
      args.cu_seqlens_q.dtype() != DataType::kInt32 || args.cu_seqlens_k.dtype() != DataType::kInt32 ||
      q.size(0) > std::size_t(std::numeric_limits<int32_t>::max()))
    return Support::No("varlen attention requires common floating precision and int32 cumulative lengths");
  std::size_t capacity = k.size(0);
  if (paged) {
    const auto &table = *args.block_table;
    if (table.ndim() != 2 || table.size(0) != batch || table.dtype() != DataType::kInt32 ||
        !k.size(1) || table.size(1) > std::size_t(std::numeric_limits<int32_t>::max()) / k.size(1) ||
        k.size(0) > std::size_t(std::numeric_limits<int32_t>::max()))
      return Support::No("varlen attention page table shape or int32 capacity is invalid");
    capacity = table.size(1) * k.size(1);
  }
  if (capacity > std::size_t(std::numeric_limits<int32_t>::max()) ||
      std::uint64_t(attrs.max_seqlen_k) > capacity)
    return Support::No("varlen attention key sequence bound exceeds storage capacity");
  if (args.alibi_slopes &&
      (args.alibi_slopes->dtype() != DataType::kFloat32 ||
       (args.alibi_slopes->shape() != Tensor::Shape{heads} &&
        args.alibi_slopes->shape() != Tensor::Shape{batch, heads})))
    return Support::No("varlen attention ALiBi slopes must be FP32 per head or per batch/head");
  if (args.softmax_lse && (args.softmax_lse->dtype() != DataType::kFloat32 ||
                           args.softmax_lse->shape() != Tensor::Shape{heads, q.size(0)}))
    return Support::No("varlen attention LSE output must be FP32 with shape heads,total_q");
  const Tensor *reads[] = {&q, &k, &v, &args.cu_seqlens_q, &args.cu_seqlens_k,
      args.alibi_slopes ? &*args.alibi_slopes : nullptr,
      args.block_table ? &*args.block_table : nullptr};
  const Tensor *writes[] = {&out, args.softmax_lse ? &*args.softmax_lse : nullptr};
  for (const auto *read : reads) {
    if (!read) continue;
    const auto support = stateful_detail::view(*read, false, require_storage);
    if (!support) return support;
  }
  for (const auto *write : writes) {
    if (!write) continue;
    auto support = stateful_detail::view(*write, true, require_storage);
    if (!support) return support;
    for (const auto *read : reads) {
      if (!read) continue;
      support = stateful_detail::relationship(*read, *write, require_storage);
      if (!support) return support;
    }
  }
  return args.softmax_lse ? stateful_detail::relationship(out, *args.softmax_lse, require_storage)
                          : Support::Yes();
}
} // namespace infini::ops::rules
