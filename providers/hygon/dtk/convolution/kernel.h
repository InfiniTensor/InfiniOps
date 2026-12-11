#pragma once

#include <infini/ops/contracts/convolution.h>

namespace infini::ops::hygon {
INFINIOPS_INTERNAL std::unique_ptr<sdk::Kernel<contracts::Convolution>>
prepare_convolution(const contracts::Convolution::Args &args,
                    const contracts::Convolution::Attrs &attrs);
} // namespace infini::ops::hygon
