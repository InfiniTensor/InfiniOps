#pragma once

#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/mul_integer.h>
#include <infini/ops/contracts/mul_scalar.h>

namespace infini::ops::nn {

// RequireRepresentable is a value precondition, not a runtime overflow check.
// Wrap is a separate disjoint-output operation on signed int32 and int64.
enum class IntegerOverflow { RequireRepresentable, Wrap };

namespace detail {
template<IntegerOverflow> struct MulOperation;
template<> struct MulOperation<IntegerOverflow::RequireRepresentable> {
  static constexpr auto call = functional::mul;
  static constexpr auto prepare = functional::prepare_mul;
};
template<> struct MulOperation<IntegerOverflow::Wrap> {
  static constexpr auto call = functional::mul_integer;
  static constexpr auto prepare = functional::prepare_mul_integer;
};
} // namespace detail

template<IntegerOverflow Overflow = IntegerOverflow::RequireRepresentable>
inline void mul(const Context &ctx, const Tensor &input, const Tensor &other, const Tensor &out,
                const Policy &policy = {}) {
  detail::MulOperation<Overflow>::call(ctx, input, other, out, {}, policy);
}

template<IntegerOverflow Overflow = IntegerOverflow::RequireRepresentable>
inline auto prepare_mul(const Context &ctx, const Tensor &input, const Tensor &other, const Tensor &out,
                        const Policy &policy = {}) {
  return detail::MulOperation<Overflow>::prepare(ctx, input, other, out, {}, policy);
}

// The scalar overload binds its floating multiplier when preparing a plan.
inline void mul(const Context &ctx, const Tensor &input, double other, const Tensor &out,
                const Policy &policy = {}) {
  functional::mul_scalar(ctx, input, out, {other}, policy);
}

inline auto prepare_mul(const Context &ctx, const Tensor &input, double other, const Tensor &out,
                        const Policy &policy = {}) {
  return functional::prepare_mul_scalar(ctx, input, out, {other}, policy);
}

} // namespace infini::ops::nn
