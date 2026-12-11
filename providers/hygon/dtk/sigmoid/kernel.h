#pragma once

#include <infini/ops/contracts/sigmoid.h>

namespace infini::ops::hygon {
INFINIOPS_INTERNAL std::unique_ptr<sdk::Kernel<contracts::Sigmoid>>
prepare_sigmoid(const contracts::Sigmoid::Args &args);
} // namespace infini::ops::hygon
