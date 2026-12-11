#pragma once

#include "../../../common/cuda_style/rotary_embedding/geometry.h"

#include <infini/ops/export.h>

namespace at {
class Tensor;
}

namespace infini::ops::hygon::linked_torch {

INFINIOPS_INTERNAL void apply_packed_rotary(
    const at::Tensor &data, const at::Tensor &positions, const at::Tensor &cache,
    const cuda_style::RotaryGeometry &geometry, const cuda_style::RotaryHeads &heads,
    std::int64_t head_size);

} // namespace infini::ops::hygon::linked_torch
