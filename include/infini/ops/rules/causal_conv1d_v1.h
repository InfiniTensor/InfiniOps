#pragma once
#include <infini/ops/rules/state_pool_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support causal_conv1d(const Context &, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1, "unsupported causal convolution rule version");
  const auto &x = a.input, &w = a.weight, &pool = a.conv_state;
  if (x.ndim() != 3 || w.ndim() != 3 || pool.ndim() != 3 || a.out.shape() != x.shape() ||
      w.size(0) != x.size(2) || w.size(1) != 1 || !w.size(2) ||
      pool.size(1) != x.size(2) || pool.size(2) != w.size(2) - 1)
    return Support::No("causal convolution requires BTC data, C1K weights and pool,C,K-1 history");
  if (!state_pool_detail::floating(x.dtype()) || w.dtype() != x.dtype() ||
      pool.dtype() != x.dtype() || a.out.dtype() != x.dtype() ||
      (a.bias && (a.bias->shape() != Tensor::Shape{x.size(2)} || a.bias->dtype() != x.dtype())) ||
      a.final_state_indices.has_value() == a.final_conv_state.has_value())
    return Support::No("causal convolution precision, bias or exclusive final destination is invalid");
  std::size_t requests = 0;
  auto support = state_pool_detail::requests(x.size(0), a.cu_seqlens, requests);
  if (!support) return support;
  if ((!a.initial_state_indices && pool.size(0) < requests) ||
      !state_pool_detail::index_vector(a.initial_state_indices, requests) ||
      !state_pool_detail::index_vector(a.final_state_indices, requests) ||
      (a.final_conv_state && (a.final_conv_state->shape() != Tensor::Shape{requests, x.size(2), w.size(2) - 1} ||
                             a.final_conv_state->dtype() != x.dtype())) ||
      x.size(1) > std::size_t(std::numeric_limits<int64_t>::max()) ||
      pool.size(0) > std::size_t(std::numeric_limits<int64_t>::max()))
    return Support::No("causal convolution request/slot dimensions exceed the state-pool contract");
  using state_pool_detail::pointer;
  return state_pool_detail::storage({&x, &w, &pool, pointer(a.bias), pointer(a.cu_seqlens),
      pointer(a.initial_state_indices), pointer(a.final_state_indices)}, pool, a.out,
      a.final_conv_state, a.final_state_indices.has_value(), storage);
}
} // namespace infini::ops::rules
