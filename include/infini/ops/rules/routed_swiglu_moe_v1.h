#pragma once
#include <infini/ops/rules/stateful_views_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support routed_swiglu_moe(const Context &, const Args &args, const Attrs &, bool require_storage, bool) {
  static_assert(Version == 1, "unsupported routed MoE rule version");
  if (args.hidden.ndim() != 2 || args.ids.ndim() != 2 || args.gate.empty() ||
      args.gate[0].ndim() != 2 || !args.hidden.size(1) || !args.ids.size(1) ||
      args.output.shape() != args.hidden.shape() || args.weights.shape() != args.ids.shape() ||
      args.ids.size(0) != args.hidden.size(0) || args.ids.size(1) > args.gate.size() ||
      args.up.size() != args.gate.size() || args.down.size() != args.gate.size())
    return Support::No("routed MoE sequence, route or expert-list dimensions do not match");
  const auto dtype = args.hidden.dtype();
  const auto h = args.hidden.size(1), m = args.gate[0].size(0);
  if (!m || (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) ||
      args.output.dtype() != dtype || args.ids.dtype() != DataType::kInt32 ||
      args.weights.dtype() != DataType::kFloat32)
    return Support::No("routed MoE requires homogeneous reduced floats and I32/FP32 routing");
  auto support = stateful_detail::view(args.output, true, require_storage);
  if (!support) return support;
  const auto validate_read = [&](const Tensor &read, bool hidden = false) {
    auto valid = stateful_detail::view(read, false, require_storage);
    return valid ? stateful_detail::relationship(read, args.output, require_storage, hidden) : valid;
  };
  support = validate_read(args.hidden, true);
  if (!support) return support;
  for (const auto *read : {&args.ids, &args.weights}) {
    support = validate_read(*read);
    if (!support) return support;
  }
  for (std::size_t i = 0; i < args.gate.size(); ++i) {
    if (args.gate[i].shape() != Tensor::Shape{m, h} || args.up[i].shape() != Tensor::Shape{m, h} ||
        args.down[i].shape() != Tensor::Shape{h, m} || args.gate[i].dtype() != dtype ||
        args.up[i].dtype() != dtype || args.down[i].dtype() != dtype)
      return Support::No("routed MoE expert matrices do not share the required shapes and dtype");
    for (const auto *read : {&args.gate[i], &args.up[i], &args.down[i]}) {
      support = validate_read(*read);
      if (!support) return support;
    }
  }
  return Support::Yes();
}
} // namespace infini::ops::rules
