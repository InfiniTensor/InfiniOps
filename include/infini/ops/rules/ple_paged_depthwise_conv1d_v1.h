#pragma once
#include <infini/ops/rules/row_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support ple_paged_depthwise_conv1d(const Context &, const Args &a, const Attrs &c,
                                   bool storage, bool) {
  static_assert(Version == 1);
  using namespace row_views;
  const auto &input = a.input;
  const auto &weight = a.weight;
  const auto &state = a.state;
  const auto &init_indices = a.init_indices;
  const auto &final_indices = a.final_indices;
  const auto &out = a.out;
  auto valid = row_views::validate({&input, &weight, &init_indices, &final_indices}, {&state, &out}, storage);
  if (!valid) return valid;
  if (!dense({&input, &weight, &state, &init_indices, &final_indices, &out}))
    return Support::No("expected contiguous storage for dense views");
  if (input.ndim() != 3 || weight.ndim() != 3 ||
      weight.size(0) != input.size(2) || weight.size(1) != 1 || weight.size(2) < 2 ||
      c.dilation <= 0 || weight.size(2)-1 > size_t(INT64_MAX / c.dilation) ||
      state.ndim() != 3 || !state.size(0) || state.size(1) != input.size(2) ||
      state.size(2) != (weight.size(2)-1) * c.dilation ||
      out.shape() != input.shape() || input.dtype() == DataType::kInt32 ||
      input.dtype() == DataType::kInt64 || !same_dtype(input.dtype(), {&weight,&state,&out}) ||
      !indices(init_indices, input.size(0)) || !indices(final_indices, input.size(0)) ||
      init_indices.dtype() != final_indices.dtype())
    return Support::No("invalid causal depthwise weights, state or slot indices");
  return Support::Yes();
}
} // namespace infini::ops::rules
