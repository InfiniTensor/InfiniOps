#pragma once

#include <infini/ops/rules/scalar_value_v1.h>
#include <infini/ops/rules/stateful_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support batch_norm_inference(const Context &, const Args &args, const Attrs &attrs,
                             bool require_storage, bool) {
  static_assert(Version == 1, "unsupported BatchNormInference rule version");
  const auto &input = args.input, &out = args.out;
  const auto data_dtype = input.dtype();
  const auto param_dtype = args.mean.dtype();
  if (input.ndim() < 2 || !input.size(1) || out.shape() != input.shape() ||
      out.dtype() != data_dtype || !scalar_detail::floating_storage(data_dtype))
    return Support::No("BatchNormInference requires matching floating input/output and positive channels");
  if (!std::isfinite(attrs.epsilon) || attrs.epsilon < 0)
    return Support::No("BatchNormInference requires finite nonnegative epsilon");
  const bool reduced = data_dtype == DataType::kFloat16 || data_dtype == DataType::kBFloat16;
  if (param_dtype != data_dtype && !(reduced && param_dtype == DataType::kFloat32))
    return Support::No("BatchNormInference parameter dtype is incompatible with input");

  const auto *scale = args.scale ? &*args.scale : nullptr;
  const auto *bias = args.bias ? &*args.bias : nullptr;
  for (const auto *parameter : {&args.mean, &args.variance, scale, bias}) {
    if (parameter && (parameter->ndim() != 1 || parameter->size(0) != input.size(1) ||
                      parameter->dtype() != param_dtype))
      return Support::No("BatchNormInference parameters must be length-C vectors of one dtype");
  }
  auto support = stateful_detail::view(out, true, require_storage);
  if (!support)
    return support;
  for (const auto *read : {&input, &args.mean, &args.variance, scale, bias}) {
    if (!read)
      continue;
    support = stateful_detail::view(*read, false, require_storage);
    if (support)
      support = stateful_detail::relationship(*read, out, require_storage);
    if (!support)
      return support;
  }
  return Support::Yes();
}
} // namespace infini::ops::rules
