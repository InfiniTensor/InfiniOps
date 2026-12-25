#pragma once

#include <infini/ops/contracts/add.h>

namespace infini::ops::hygon {
// Modern execution admits the exact aliases validated by Add.
INFINIOPS_INTERNAL std::unique_ptr<sdk::Kernel<contracts::Add>>
prepare_add(const contracts::Add::Args &args);
// The frozen base has already resolved broadcast metadata during construction;
// this overload retains its original submission policy and arithmetic path.
INFINIOPS_INTERNAL std::unique_ptr<sdk::Kernel<contracts::Add>>
prepare_add(const contracts::Add::Args &args, const Tensor::Strides &input_strides,
            const Tensor::Strides &other_strides, bool input_contiguous, bool other_contiguous);
} // namespace infini::ops::hygon
