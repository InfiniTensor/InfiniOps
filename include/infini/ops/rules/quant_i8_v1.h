#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
namespace quant_i8_detail {
inline bool floating(DataType dtype) {
  return dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 ||
         dtype == DataType::kFloat32;
}

template <class Args>
Support operands(const Args &args) {
  std::size_t count = 0;
  if (!floating(args.x.dtype()) || args.packed.dtype() != DataType::kInt8 ||
      args.scale.dtype() != DataType::kFloat32 || args.x.shape() != args.packed.shape() ||
      !unary_detail::element_count(args.x, count))
    return Support::No("I8 conversion requires matching floating/packed shapes and FP32 scales");
  return Support::Yes();
}

template <class Args>
Support scalar_scale(const Args &args) {
  std::size_t count = 0;
  if (!unary_detail::element_count(args.scale, count) || count != 1)
    return Support::No("per-tensor I8 conversion requires a scalar scale");
  return operands(args);
}
} // namespace quant_i8_detail

template <unsigned Version, class Args, class Attrs>
Support per_tensor_quant_i8(const Context &, const Args &args, const Attrs &attrs,
                           bool require_storage, bool) {
  static_assert(Version == 1, "unsupported per-tensor I8 quantization rule");
  auto support = quant_i8_detail::scalar_scale(args);
  if (!support)
    return support;
  const auto disjoint = unary_detail::Aliasing::Disjoint;
  support = unary_detail::validate_storage(args.x, args.packed, require_storage, disjoint);
  if (!support)
    return support;
  support = unary_detail::validate_storage(args.scale, args.packed, require_storage, disjoint);
  if (!support || attrs.is_static || !args.x.numel())
    return support;
  return unary_detail::validate_storage(args.x, args.scale, require_storage, disjoint);
}

template <unsigned Version, class Args, class Attrs>
Support per_channel_quant_i8(const Context &, const Args &args, const Attrs &,
                            bool require_storage, bool) {
  static_assert(Version == 1, "unsupported per-channel I8 quantization rule");
  auto support = quant_i8_detail::operands(args);
  if (!support)
    return support;
  if (args.x.ndim() != 2 || !args.x.size(1) ||
      args.scale.shape() != Tensor::Shape{args.x.size(0), 1})
    return Support::No("per-channel I8 quantization requires matrix rows and one scale per row");
  const auto disjoint = unary_detail::Aliasing::Disjoint;
  support = unary_detail::validate_storage(args.x, args.packed, require_storage, disjoint);
  if (!support)
    return support;
  support = unary_detail::validate_storage(args.x, args.scale, require_storage, disjoint);
  if (!support)
    return support;
  return unary_detail::validate_storage(args.packed, args.scale, require_storage, disjoint);
}

template <unsigned Version, class Args, class Attrs>
Support per_tensor_dequant_i8(const Context &, const Args &args, const Attrs &,
                             bool require_storage, bool) {
  static_assert(Version == 1, "unsupported per-tensor I8 dequantization rule");
  auto support = quant_i8_detail::scalar_scale(args);
  if (!support)
    return support;
  const auto disjoint = unary_detail::Aliasing::Disjoint;
  support = unary_detail::validate_storage(args.packed, args.x, require_storage, disjoint);
  if (!support)
    return support;
  return unary_detail::validate_storage(args.scale, args.x, require_storage, disjoint);
}
} // namespace infini::ops::rules
