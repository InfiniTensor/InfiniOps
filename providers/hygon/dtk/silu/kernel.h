#pragma once

#include <infini/ops/contracts/silu.h>

namespace infini::ops::hygon {
INFINIOPS_INTERNAL std::unique_ptr<sdk::Kernel<contracts::Silu>>
prepare_silu(const contracts::Silu::Args &args);
} // namespace infini::ops::hygon
