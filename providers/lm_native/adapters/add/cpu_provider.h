#pragma once
#include "borrowed_tensor.h"
#include "lm_add_cpu.h"

namespace infini::ops::lm_add {
using Cpu = LmAddCpuAdapter;
}

namespace infini::ops::compat {
// Only the explicit full signature borrows. The inherited short overload keeps
// the Key's alpha=1 rule and original virtual entry. No dispatch is added here.
template <>
INFINIOPS_INTERNAL void execute_native<Add, lm_add::Cpu, AddOverload0, true>(
    const lm_add::Cpu &kernel, const AddOverload0::Args &args) {
  kernel.run(lm_add::BorrowedTensor(std::get<0>(args)),
             lm_add::BorrowedTensor(std::get<1>(args)), std::get<2>(args),
             lm_add::BorrowedTensor(std::get<3>(args)));
}
} // namespace infini::ops::compat
