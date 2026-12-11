#pragma once

#include <infini/ops/contracts/softmax.h>

namespace infini::ops::hygon {
INFINIOPS_INTERNAL std::unique_ptr<sdk::Kernel<contracts::Softmax>>
prepare_softmax(const contracts::Softmax::Args &args, std::size_t axis);
} // namespace infini::ops::hygon
