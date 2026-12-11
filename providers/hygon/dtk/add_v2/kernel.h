#pragma once

#include <infini/ops/contracts/add_v2.h>

namespace infini::ops::hygon {
// Modern execution admits the exact aliases validated by AddV2.
INFINIOPS_INTERNAL std::unique_ptr<sdk::Kernel<contracts::AddV2>>
prepare_add(const contracts::AddV2::Args &args);
// The frozen base has already resolved broadcast metadata during construction;
// this overload retains its original submission policy and arithmetic path.
INFINIOPS_INTERNAL std::unique_ptr<sdk::Kernel<contracts::AddV2>>
prepare_add(const contracts::AddV2::Args &args, const Tensor::Strides &input_strides,
            const Tensor::Strides &other_strides, bool input_contiguous, bool other_contiguous);
} // namespace infini::ops::hygon
