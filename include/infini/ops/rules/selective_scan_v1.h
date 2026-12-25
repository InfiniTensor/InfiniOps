#pragma once
#include <infini/ops/rules/stateful_views_v1.h>
#include <infini/ops/rules/quant_i8_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support selective_scan(const Context &, const Args &args, const Attrs &,
                             bool require_storage, bool) {
  static_assert(Version == 1, "unsupported selective scan rule version");
  if (args.x.ndim() != 3 || args.b.ndim() != 3 || args.state.ndim() != 3 ||
      args.output.shape() != args.x.shape() || args.dt.shape() != args.x.shape() ||
      args.gate.shape() != args.x.shape() || args.c.shape() != args.b.shape())
    return Support::No("selective scan requires matching rank-three sequence data");
  const auto batch = args.x.size(0), length = args.x.size(1),
             channels = args.x.size(2), states = args.b.size(2);
  if (args.b.size(0) != batch || args.b.size(1) != length ||
      args.a_log.shape() != Tensor::Shape{channels, states} ||
      args.d.shape() != Tensor::Shape{channels} || args.dt_bias.shape() != Tensor::Shape{channels} ||
      args.state.size(0) < batch || args.state.size(1) != channels || args.state.size(2) != states)
    return Support::No("selective scan parameters or state-pool dimensions do not match");
  const auto dtype = args.x.dtype(), parameter_dtype = args.a_log.dtype();
  if (!quant_i8_detail::floating(dtype) || args.output.dtype() != dtype ||
      args.dt.dtype() != dtype || args.b.dtype() != dtype || args.c.dtype() != dtype ||
      args.gate.dtype() != dtype || args.dt_bias.dtype() != dtype ||
      (parameter_dtype != dtype && parameter_dtype != DataType::kFloat32) ||
      args.d.dtype() != parameter_dtype || args.state.dtype() != DataType::kFloat32)
    return Support::No("selective scan data/parameter precision or FP32 state dtype is invalid");
  const Tensor *reads[] = {&args.x, &args.dt, &args.b, &args.c, &args.a_log, &args.d,
                           &args.gate, &args.dt_bias};
  const Tensor *writes[] = {&args.output, &args.state};
  for (const auto *read : reads) {
    auto support = stateful_detail::view(*read, false, require_storage);
    if (!support) return support;
  }
  for (const auto *write : writes) {
    auto support = stateful_detail::view(*write, true, require_storage);
    if (!support) return support;
    for (const auto *read : reads) {
      support = stateful_detail::relationship(*read, *write, require_storage,
          write == &args.output && read == &args.x);
      if (!support) return support;
    }
  }
  return stateful_detail::relationship(args.output, args.state, require_storage);
}
} // namespace infini::ops::rules
