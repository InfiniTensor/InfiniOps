#pragma once

#include <infini/ops/runtime.h>

namespace infini::ops::metax {

struct AddView {
  const Tensor::Shape &shape;
  const Tensor::Strides &strides;
  DataType dtype;
};

template <Device::Type DeviceType>
INFINIOPS_INTERNAL void submit_aten_add(int ordinal, const void *input, AddView input_view,
                                       const void *other, AddView other_view, double alpha,
                                       void *out, AddView out_view);

} // namespace infini::ops::metax
