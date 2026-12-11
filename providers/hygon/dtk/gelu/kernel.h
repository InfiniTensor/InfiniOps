#pragma once

#include <infini/ops/contracts/gelu.h>

namespace infini::ops::hygon {
INFINIOPS_INTERNAL std::unique_ptr<sdk::Kernel<contracts::Gelu>>
prepare_gelu(const contracts::Gelu::Args &args);
} // namespace infini::ops::hygon
