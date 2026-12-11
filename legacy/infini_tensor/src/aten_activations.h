#pragma once

#include <infini/ops/compat/generated.h>

namespace infini::ops::compat {

template <class Op, auto Submit> class LegacyAtenUnary final : public Op {
public:
  using Op::Op;

  void operator()(Tensor input, Tensor out) const override {
    Submit(this->execution_context(out.device()), input, out);
  }
};

template <auto Submit> class LegacyAtenGelu final : public Gelu {
public:
  using Gelu::Gelu;

  void operator()(Tensor input, std::string approximate, Tensor out) const override {
    Submit(this->execution_context(out.device()), input, approximate, out);
  }
};

} // namespace infini::ops::compat
