#pragma once

#include "../../../common/cuda_style/rotary_embedding/geometry.h"

#include <infini/ops/runtime.h>
#include <optional>

namespace infini::ops::metax {

struct AtenRotaryView {
  const void *data;
  Tensor::ShapeView shape;
  Tensor::StridesView strides;
  DataType dtype;
};

template <Device::Type DeviceType>
INFINIOPS_INTERNAL void submit_aten_rotary(
    int ordinal, const cuda_style::RotaryGeometry &geometry, std::int64_t head_size,
    AtenRotaryView positions, AtenRotaryView query, std::optional<AtenRotaryView> key,
    AtenRotaryView cache);

} // namespace infini::ops::metax
