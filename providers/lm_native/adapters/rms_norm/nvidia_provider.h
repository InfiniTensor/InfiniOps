#pragma once
#include "borrowed_tensor.h"
#include "lm_rms_nvidia.h"

namespace infini::ops::lm_rms {
using Nvidia = LmRmsNvidiaAdapter;
}

namespace infini::ops::compat {
template <>
INFINIOPS_INTERNAL void
execute_native<RmsNorm, lm_rms::Nvidia, RmsNormOverload1, true>(
    const lm_rms::Nvidia &kernel, const RmsNormOverload1::Args &args) {
  // run_short calls the most-derived NVIDIA run, including its empty guard.
  kernel.run_short(lm_rms::BorrowedTensor(std::get<0>(args)),
                   lm_rms::BorrowedTensor(std::get<1>(args)),
                   lm_rms::BorrowedTensor(std::get<2>(args)));
}

template <>
INFINIOPS_INTERNAL void
execute_native<RmsNorm, lm_rms::Nvidia, RmsNormOverload0, true>(
    const lm_rms::Nvidia &kernel, const RmsNormOverload0::Args &args) {
  kernel.run(lm_rms::BorrowedTensor(std::get<0>(args)),
             lm_rms::BorrowedTensor(std::get<1>(args)), std::get<2>(args),
             lm_rms::BorrowedTensor(std::get<3>(args)));
}
} // namespace infini::ops::compat
