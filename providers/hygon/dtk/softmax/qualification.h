#pragma once

#include <infini/ops/contracts/softmax.h>

#include "../../../common/cuda_style/softmax/domain.h"
#include "../common/device_qualification.h"

namespace infini::ops::hygon {

template <class Backend>
Support qualify_softmax(const Context &context, const contracts::Softmax::Args &args,
                        const contracts::Softmax::Attrs &attrs) {
  if (args.input.dtype() != args.out.dtype())
    return Support::No("Softmax requires matching storage types");
  std::size_t axis = 0;
  if (!rules::reduction_detail::axis_index(args.input, attrs.dim, axis))
    return Support::No("Hygon Softmax axis is out of range");
  const auto width = args.input.size(axis);
  constexpr auto max_rows = cuda_style::softmax_grid_extent * cuda_style::softmax_grid_extent;
  if (width && args.out.numel() / width > max_rows)
    return Support::No("Hygon Softmax exceeds the row grid limit");
  return qualify_current_device<Backend>(context, "Softmax");
}
} // namespace infini::ops::hygon
