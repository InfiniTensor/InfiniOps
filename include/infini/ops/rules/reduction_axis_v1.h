#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
namespace reduction_detail {
inline bool axis_index(const Tensor &input, std::int64_t axis, std::size_t &index) {
  const auto rank = static_cast<std::int64_t>(input.ndim());
  if (axis < -rank || axis >= rank)
    return false;
  index = static_cast<std::size_t>(axis < 0 ? axis + rank : axis);
  return true;
}
} // namespace reduction_detail

template <unsigned Version, class Args, class Attrs>
Support softmax(const Context &context, const Args &args, const Attrs &attrs,
                bool require_storage, bool permits_exact_input_alias) {
  static_assert(Version == 1, "unsupported Softmax rule version");
  std::size_t axis = 0, elements = 0;
  if (!reduction_detail::axis_index(args.input, attrs.dim, axis) ||
      !unary_detail::element_count(args.input, elements))
    return Support::No("Softmax axis or input size is out of range");
  return unary_pointwise<1>(context, args, attrs, require_storage,
                            permits_exact_input_alias);
}

template <unsigned Version, class Args, class Attrs>
Support softmax_cast(const Context &, const Args &args, const Attrs &attrs,
                     bool require_storage, bool) {
  static_assert(Version == 1, "unsupported Softmax cast rule version");
  const auto floating = [](DataType type) {
    return type == DataType::kFloat16 || type == DataType::kBFloat16 ||
           type == DataType::kFloat32 || type == DataType::kFloat64;
  };
  const auto &input = args.input;
  const auto &out = args.out;
  if (!floating(input.dtype()) || !floating(out.dtype()) ||
      input.dtype() == out.dtype() || input.shape() != out.shape())
    return Support::No("Softmax cast requires identical shapes and distinct floating dtypes");
  std::size_t axis = 0, elements = 0;
  if (!reduction_detail::axis_index(input, attrs.dim, axis) ||
      !unary_detail::element_count(input, elements))
    return Support::No("Softmax axis or input size is out of range");
  return unary_detail::validate_storage(input, out, require_storage,
                                        unary_detail::Aliasing::Disjoint);
}

template <unsigned Version, class Args, class Attrs>
Support sum(const Context &, const Args &args, const Attrs &attrs,
            bool require_storage, bool) {
  static_assert(Version == 1, "unsupported Sum rule version");
  const auto &input = args.input;
  const auto &out = args.out;
  if (input.dtype() != out.dtype())
    return Support::No("Sum input and output dtypes must match");
  std::vector<bool> reduced(input.ndim(), !attrs.dim || attrs.dim->empty());
  if (attrs.dim) {
    for (const auto value : *attrs.dim) {
      std::size_t axis = 0;
      if (!reduction_detail::axis_index(input, value, axis) || reduced[axis])
        return Support::No("Sum axes must be valid and unique");
      reduced[axis] = true;
    }
  }
  Tensor::Shape shape;
  for (std::size_t i = 0; i < input.ndim(); ++i) {
    if (!reduced[i])
      shape.push_back(input.size(i));
    else if (attrs.keepdim)
      shape.push_back(1);
  }
  std::size_t elements = 0;
  if (out.shape() != shape || !unary_detail::element_count(input, elements))
    return Support::No("Sum output shape or input element count is invalid");
  return unary_detail::validate_storage(input, out, require_storage,
                                        unary_detail::Aliasing::Disjoint);
}

namespace reduction_detail {
template <class Args, class Attrs>
Support argmax_geometry(const Args &args, const Attrs &attrs, bool require_storage) {
  const auto &input = args.input;
  const auto &out = args.out;
  std::size_t elements = 0;
  if (!unary_detail::element_count(input, elements))
    return Support::No("Argmax input size is out of range");
  if (!attrs.dim) {
    if (!elements || out.ndim() != (attrs.keepdim ? input.ndim() : 0))
      return Support::No("invalid flattened Argmax domain or output rank");
    for (const auto extent : out.shape())
      if (extent != 1)
        return Support::No("flattened Argmax kept dimensions must be one");
  } else {
    std::size_t axis = 0;
    if (!reduction_detail::axis_index(input, *attrs.dim, axis) || !input.size(axis))
      return Support::No("Argmax requires a valid nonempty reduction dimension");
    if (out.ndim() != input.ndim() - (attrs.keepdim ? 0 : 1))
      return Support::No("Argmax output rank does not match the reduction");
    for (std::size_t i = 0, j = 0; i < input.ndim(); ++i) {
      if (i == axis && !attrs.keepdim)
        continue;
      if (out.size(j++) != (i == axis ? 1 : input.size(i)))
        return Support::No("Argmax output shape does not match the reduction");
    }
  }
  return unary_detail::validate_storage(input, out, require_storage,
                                        unary_detail::Aliasing::Disjoint);
}
} // namespace reduction_detail

template <unsigned Version, class Args, class Attrs>
Support argmax(const Context &, const Args &args, const Attrs &attrs,
               bool require_storage, bool) {
  static_assert(Version == 1, "unsupported Argmax rule version");
  if (args.out.dtype() != DataType::kInt64 ||
      (args.input.dtype() != DataType::kFloat16 && args.input.dtype() != DataType::kBFloat16 &&
       args.input.dtype() != DataType::kFloat32))
    return Support::No("Argmax requires floating input and int64 output");
  return reduction_detail::argmax_geometry(args, attrs, require_storage);
}

template <unsigned Version, class Args, class Attrs>
Support argmax_numeric(const Context &, const Args &args, const Attrs &attrs,
                       bool require_storage, bool) {
  static_assert(Version == 1, "unsupported numeric Argmax rule version");
  if (args.out.dtype() != DataType::kInt64 ||
      (args.input.dtype() != DataType::kFloat64 && args.input.dtype() != DataType::kInt32))
    return Support::No("Numeric Argmax requires float64 or int32 input and int64 output");
  return reduction_detail::argmax_geometry(args, attrs, require_storage);
}
} // namespace infini::ops::rules
