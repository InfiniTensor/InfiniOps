#pragma once
#include "borrowed_tensor.h"
#include "lm_add_nvidia.h"

namespace infini::ops::lm_add {
using Nvidia = LmAddNvidiaAdapter;
}

namespace infini::ops::compat {
template <>
INFINIOPS_INTERNAL void execute_native<Add, lm_add::Nvidia, AddOverload0, true>(
    const lm_add::Nvidia &kernel, const AddOverload0::Args &args) {
  kernel.run(lm_add::BorrowedTensor(std::get<0>(args)),
             lm_add::BorrowedTensor(std::get<1>(args)), std::get<2>(args),
             lm_add::BorrowedTensor(std::get<3>(args)));
}
} // namespace infini::ops::compat
