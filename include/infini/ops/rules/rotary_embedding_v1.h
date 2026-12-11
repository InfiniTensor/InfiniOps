#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>
#include <infini/ops/rules/scalar_value_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support rotary_embedding(const Context &, const Args &args, const Attrs &attrs,
                         bool require_storage, bool) {
  static_assert(Version == 1, "unsupported packed rotary rule version");
  const auto &p = args.positions;
  const auto &q = args.query;
  const auto &cache = args.cos_sin_cache;
  if ((p.ndim() != 1 && p.ndim() != 2) || p.dtype() != DataType::kInt64 ||
      !scalar_detail::floating_storage(q.dtype()) ||
      !scalar_detail::floating_storage(cache.dtype()) ||
      cache.ndim() != 2 || cache.size(1) % 2 || attrs.head_size <= 0 ||
      attrs.rope_dim_offset < 0 ||
      cache.size(1) > static_cast<std::size_t>(attrs.head_size) ||
      static_cast<std::size_t>(attrs.rope_dim_offset) >
          static_cast<std::size_t>(attrs.head_size) - cache.size(1))
    return Support::No("packed rotary positions, head size, offset or cache width is invalid");
  const auto heads = [&](const Tensor &tensor) -> std::size_t {
    if ((tensor.ndim() != p.ndim() + 1 && tensor.ndim() != p.ndim() + 2) ||
        tensor.dtype() != q.dtype())
      return 0;
    for (std::size_t i = 0; i < p.ndim(); ++i)
      if (tensor.size(i) != p.size(i))
        return 0;
    const auto head_size = static_cast<std::size_t>(attrs.head_size);
    if (tensor.ndim() == p.ndim() + 2)
      return tensor.size(-1) == head_size ? tensor.size(-2) : 0;
    return tensor.size(-1) % head_size ? 0 : tensor.size(-1) / head_size;
  };
  const auto query_heads = heads(q);
  const auto key_heads = args.key ? heads(*args.key) : query_heads;
  if (!query_heads || !key_heads || query_heads % key_heads)
    return Support::No("packed rotary query/key shapes or grouped-head counts are invalid");
  std::size_t tokens = 0;
  if (!unary_detail::element_count(p, tokens) || (tokens && !cache.size(0)))
    return Support::No("packed rotary token count or position table is invalid");
  const auto validate_mutable = [&](const Tensor &tensor) {
    auto valid = unary_detail::validate_storage(tensor, tensor, require_storage,
                                               unary_detail::Aliasing::ExactInput);
    if (!valid)
      return valid;
    for (const auto *read : {&p, &cache}) {
      valid = unary_detail::validate_storage(*read, tensor, require_storage,
                                             unary_detail::Aliasing::Disjoint);
      if (!valid)
        return valid;
    }
    return Support::Yes();
  };
  auto support = validate_mutable(q);
  if (!support || !args.key)
    return support;
  support = validate_mutable(*args.key);
  if (!support)
    return support;
  return unary_detail::validate_storage(*args.key, q, require_storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace infini::ops::rules
