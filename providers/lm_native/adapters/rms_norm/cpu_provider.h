#pragma once
#include "borrowed_tensor.h"
#include "lm_rms_cpu.h"

namespace infini::ops::lm_rms {
using Cpu = LmRmsCpuAdapter;
}

namespace infini::ops::compat {
// Exact formal entries preserve live full epsilon and stored short epsilon.
// No public Key downcast is needed by the private owning preparation base.
template <>
INFINIOPS_INTERNAL void
execute_native<RmsNorm, lm_rms::Cpu, RmsNormOverload0, true>(
    const lm_rms::Cpu &kernel, const RmsNormOverload0::Args &args) {
  kernel.run(lm_rms::BorrowedTensor(std::get<0>(args)),
             lm_rms::BorrowedTensor(std::get<1>(args)), std::get<2>(args),
             lm_rms::BorrowedTensor(std::get<3>(args)));
}
template <>
INFINIOPS_INTERNAL void
execute_native<RmsNorm, lm_rms::Cpu, RmsNormOverload1, true>(
    const lm_rms::Cpu &kernel, const RmsNormOverload1::Args &args) {
  kernel.run_short(lm_rms::BorrowedTensor(std::get<0>(args)),
                   lm_rms::BorrowedTensor(std::get<1>(args)),
                   lm_rms::BorrowedTensor(std::get<2>(args)));
}
} // namespace infini::ops::compat
