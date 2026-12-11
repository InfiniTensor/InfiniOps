#pragma once

#include <infini/ops/export.h>
#include <infini/rt.h>

#include <cstdint>
#include <vector>

namespace infini::ops {

// False leaves the output untouched and signals the caller to use WithIndices.
INFINIOPS_API bool TryMaxPool2dValues(
    infini::rt::TensorView input, const std::vector<std::int64_t> &kernel_size,
    const std::vector<std::int64_t> &stride, const std::vector<std::int64_t> &padding,
    const std::vector<std::int64_t> &dilation, bool ceil_mode, infini::rt::TensorView output,
    void *stream);

} // namespace infini::ops
