#pragma once

#include "base/mamba_selective_scan_precomputed_a.h"

namespace infini::ops {
template <>
class Operator<MambaSelectiveScanPrecomputedA, Device::Type::kMoore> final
    : public MambaSelectiveScanPrecomputedA {
 public:
  using MambaSelectiveScanPrecomputedA::MambaSelectiveScanPrecomputedA;

  static bool supports(Tensor out, const Tensor x, const Tensor dt,
                       const Tensor b, const Tensor c, const Tensor a_negative,
                       const Tensor d, const Tensor gate, const Tensor dt_bias,
                       Tensor state);
  void operator()(Tensor out, const Tensor x, const Tensor dt, const Tensor b,
                  const Tensor c, const Tensor a_negative, const Tensor d,
                  const Tensor gate, const Tensor dt_bias,
                  Tensor state) const override;
};
}  // namespace infini::ops
