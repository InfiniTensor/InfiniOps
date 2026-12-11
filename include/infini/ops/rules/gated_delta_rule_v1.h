#pragma once
#include <infini/ops/rules/state_pool_v1.h>

namespace infini::ops::rules {
namespace gated_delta_detail {
template <bool Chunk, class Args, class Attrs>
Support validate(const Args &a, const Attrs &at, bool storage) {
  const auto &q = a.q, &k = a.k, &v = a.v, &pool = a.initial_state;
  if (q.ndim() != 4 || k.shape() != q.shape() || v.ndim() != 4 || a.out.shape() != v.shape() ||
      pool.ndim() != 4 || a.g.ndim() != 3 || a.beta.shape() != a.g.shape())
    return Support::No("gated delta requires BTHD data, BTH gates and pool,Hv,Dv,Dk state");
  const auto batch = q.size(0), tokens = q.size(1), hk = q.size(2), hv = v.size(2),
             dk = q.size(3), dv = v.size(3);
  if (!hk || !hv || hv % hk || !dk || !dv || v.size(0) != batch || v.size(1) != tokens ||
      a.g.shape() != Tensor::Shape{batch, tokens, hv} || pool.size(1) != hv ||
      pool.size(2) != dv || pool.size(3) != dk ||
      !state_pool_detail::floating(q.dtype()) || !state_pool_detail::floating(a.g.dtype()) ||
      a.beta.dtype() != a.g.dtype() || k.dtype() != q.dtype() || v.dtype() != q.dtype() ||
      pool.dtype() != q.dtype() || a.out.dtype() != q.dtype() ||
      a.final_state_indices.has_value() == a.final_state.has_value())
    return Support::No("gated delta grouping, precision or exclusive final destination is invalid");
  std::optional<Tensor> cu;
  if constexpr (Chunk) {
    if (a.cu_seqlens) cu.emplace(*a.cu_seqlens);
    if (at.chunk_size <= 0 || std::uint64_t(at.chunk_size) > std::numeric_limits<std::size_t>::max())
      return Support::No("gated delta chunk size must be positive and fit size_t");
  }
  std::size_t requests = 0;
  auto support = state_pool_detail::requests(batch, cu, requests);
  if (!support) return support;
  if ((!a.initial_state_indices && pool.size(0) < requests) ||
      !state_pool_detail::index_vector(a.initial_state_indices, requests) ||
      !state_pool_detail::index_vector(a.final_state_indices, requests) ||
      (a.final_state && (a.final_state->shape() != Tensor::Shape{requests, hv, dv, dk} ||
                         a.final_state->dtype() != q.dtype())) ||
      tokens > std::size_t(std::numeric_limits<int64_t>::max()) ||
      pool.size(0) > std::size_t(std::numeric_limits<int64_t>::max()))
    return Support::No("gated delta request/slot dimensions exceed the state-pool contract");
  using state_pool_detail::pointer;
  return state_pool_detail::storage({&q, &k, &v, &a.g, &a.beta, &pool, pointer(cu),
      pointer(a.initial_state_indices), pointer(a.final_state_indices)}, pool, a.out,
      a.final_state, a.final_state_indices.has_value(), storage, &v);
}
} // namespace gated_delta_detail
template <unsigned Version, class Args, class Attrs>
Support chunk_gated_delta_rule(const Context &, const Args &a, const Attrs &at, bool storage, bool) {
  static_assert(Version == 1, "unsupported chunk gated delta rule version");
  return gated_delta_detail::validate<true>(a, at, storage);
}
template <unsigned Version, class Args, class Attrs>
Support recurrent_gated_delta_rule(const Context &, const Args &a, const Attrs &at, bool storage, bool) {
  static_assert(Version == 1, "unsupported recurrent gated delta rule version");
  return gated_delta_detail::validate<false>(a, at, storage);
}
} // namespace infini::ops::rules
