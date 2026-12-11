#pragma once

#include <infini/ops/contracts/relu.h>

namespace infini::ops::hygon {
// The typed provider and the frozen interface prepare the same owning kernel.
// Compatibility keeps its original qualification and object protocol.
INFINIOPS_INTERNAL std::unique_ptr<sdk::Kernel<contracts::Relu>>
prepare_relu(const contracts::Relu::Args &args);
} // namespace infini::ops::hygon
