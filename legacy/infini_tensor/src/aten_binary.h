#pragma once

#include <infini/ops/compat/generated.h>

namespace infini::ops::compat {

template <auto Submit> class LegacyAtenAdd final : public Add {
public:
  LegacyAtenAdd(Tensor input, Tensor other, double alpha, Tensor out)
      : Add(input, other, alpha, out), device_(out.device()) {}

  LegacyAtenAdd(Tensor input, Tensor other, Tensor out)
      : LegacyAtenAdd(input, other, 1.0, out) {}

  void operator()(Tensor input, Tensor other, double alpha, Tensor out) const override {
    const Tensor lhs(input.data(), input_shape_, input_type_, device_, input_strides_);
    const Tensor rhs(other.data(), other_shape_, other_type_, device_, other_strides_);
    const Tensor result(out.data(), out_shape_, out_type_, device_, out_strides_);
    Submit(lhs, rhs, alpha, result);
  }

private:
  Device device_;
};

template <class Op, auto Submit> class LegacyAtenBinary final : public Op {
public:
  using Op::Op;

  void operator()(Tensor input, Tensor other, Tensor out) const override {
    Submit(this->execution_context(out.device()), input, other, out);
  }
};

template <auto Submit> class LegacyAtenCat final : public Cat {
public:
  using Cat::Cat;

  void operator()(std::vector<Tensor> inputs, std::int64_t dim, Tensor out) const override {
    Submit(execution_context(out.device()), inputs, dim, out);
  }
};

} // namespace infini::ops::compat
