#pragma once
#include <infini/ops/rules/stateful_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support convolution(const Context &, const Args &a, const Attrs &at, bool storage, bool) {
  static_assert(Version == 1, "unsupported spatial convolution rule");
  const auto rank = a.input.ndim();
  if (rank < 3 || rank > 5 || a.weight.ndim() != rank || a.out.ndim() != rank ||
      at.stride.size() != rank - 2 || at.padding.size() != rank - 2 || at.dilation.size() != rank - 2 ||
      at.groups <= 0 || a.input.dtype() != a.weight.dtype() || a.input.dtype() != a.out.dtype() ||
      (a.input.dtype() != DataType::kFloat16 && a.input.dtype() != DataType::kBFloat16 &&
       a.input.dtype() != DataType::kFloat32) || a.input.size(1) % std::size_t(at.groups) ||
      a.weight.size(0) % std::size_t(at.groups) || a.weight.size(1) != a.input.size(1) / std::size_t(at.groups) ||
      a.out.size(0) != a.input.size(0) || a.out.size(1) != a.weight.size(0) ||
      (a.bias && (a.bias->shape() != Tensor::Shape{a.out.size(1)} || a.bias->dtype() != a.input.dtype())))
    return Support::No("convolution requires NC spatial grouped tensors, matching dtypes, bias and explicit axis options");
  const auto limit = std::size_t(std::numeric_limits<int64_t>::max());
  std::size_t kernel_elements = 1;
  for (std::size_t d = 0; d < rank - 2; ++d) {
    const auto input = a.input.size(d + 2), kernel = a.weight.size(d + 2);
    const auto s = at.stride[d], p = at.padding[d], dilation = at.dilation[d];
    if (s <= 0 || p < 0 || dilation <= 0 || !kernel || input > limit ||
        std::size_t(p) > (limit - input) / 2 || kernel - 1 > (limit - 1) / std::size_t(dilation) ||
        kernel > unary_detail::max_span / kernel_elements)
      return Support::No("convolution axis options or dilated extent overflow");
    kernel_elements *= kernel;
    const auto padded = input + 2 * std::size_t(p), effective = (kernel - 1) * std::size_t(dilation) + 1;
    if (padded < effective || a.out.size(d + 2) != (padded - effective) / std::size_t(s) + 1)
      return Support::No("convolution output shape differs from the cross-correlation formula");
  }
  for (const auto *t : {&a.input, &a.weight, a.bias ? &*a.bias : nullptr}) {
    if (!t) continue;
    auto support = stateful_detail::view(*t, false, storage);
    if (!support) return support;
    support = stateful_detail::relationship(*t, a.out, storage);
    if (!support) return support;
  }
  return stateful_detail::view(a.out, true, storage);
}

template <unsigned Version, class Args, class Attrs>
Support conv2d(const Context &context, const Args &args, const Attrs &attrs,
               bool require_storage, bool check_values) {
  if (args.input.ndim() != 4 || args.input.dtype() != DataType::kFloat32)
    return Support::No("Conv2d requires rank-four FP32 input");
  return convolution<Version>(context, args, attrs, require_storage, check_values);
}
} // namespace infini::ops::rules
