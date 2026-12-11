#pragma once

#include <infini/ops/runtime.h>

#include <cstdint>
#include <optional>

namespace infini::ops::metax {

struct ArgmaxView {
  const Tensor::Shape &shape;
  const Tensor::Strides &strides;
  DataType dtype;
};

INFINIOPS_INTERNAL void submit_argmax(void *stream, int ordinal, const void *input,
                                     ArgmaxView input_view, void *out, ArgmaxView out_view,
                                     std::optional<std::int64_t> dim, bool keepdim);

} // namespace infini::ops::metax
