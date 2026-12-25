#pragma once

#include <infini/ops/contracts/silu_and_mul.h>
#include <infini/ops/contracts/silu_and_mul_staged.h>
#include <infini/ops/contracts/silu_and_mul_staged_sigmoid.h>

namespace infini::ops::nn {

// Both staged modes round the gate to storage precision before multiplying.
// Their FP32 gate evaluations differ, so tuning must never exchange them.
enum class SiluArithmetic {
  RoundOutput,
  RoundGateExp,     // x / (1 + exp(-x))
  RoundGateSigmoid, // x * sigmoid(x), FP16 storage only
};

namespace detail {
template<SiluArithmetic> struct SiluOperation;
template<> struct SiluOperation<SiluArithmetic::RoundOutput> {
  static constexpr auto call = functional::silu_and_mul;
  static constexpr auto prepare = functional::prepare_silu_and_mul;
};
template<> struct SiluOperation<SiluArithmetic::RoundGateExp> {
  static constexpr auto call = functional::silu_and_mul_staged;
  static constexpr auto prepare = functional::prepare_silu_and_mul_staged;
};
template<> struct SiluOperation<SiluArithmetic::RoundGateSigmoid> {
  static constexpr auto call = functional::silu_and_mul_staged_sigmoid;
  static constexpr auto prepare = functional::prepare_silu_and_mul_staged_sigmoid;
};
} // namespace detail

template<SiluArithmetic Arithmetic = SiluArithmetic::RoundOutput>
inline void silu_and_mul(const Context &ctx, const Tensor &input, const Tensor &out,
                         const Policy &policy = {}) {
  detail::SiluOperation<Arithmetic>::call(ctx, input, out, {}, policy);
}

template<SiluArithmetic Arithmetic = SiluArithmetic::RoundOutput>
inline auto prepare_silu_and_mul(const Context &ctx, const Tensor &input, const Tensor &out,
                                 const Policy &policy = {}) {
  return detail::SiluOperation<Arithmetic>::prepare(ctx, input, out, {}, policy);
}

} // namespace infini::ops::nn
