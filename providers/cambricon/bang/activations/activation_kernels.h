#pragma once

#include <cnrt.h>
#include <cstddef>

namespace infini::ops::cambricon {

struct UnaryLayout {
  const std::size_t *shape;
  const std::ptrdiff_t *input_strides;
  const std::ptrdiff_t *out_strides;
  int rank;
  std::size_t elements;
  bool input_contiguous;
  bool out_contiguous;
};

void LaunchDenseGelu(cnrtQueue_t queue, cnrtDim3_t grid, const void *input, void *out,
                     int count, bool approximate);

template <class Storage, bool silu>
void LaunchSigmoidFamily(cnrtQueue_t queue, cnrtDim3_t grid,
                         const void *input, void *out, void *workspace,
                         UnaryLayout layout);

void LaunchWideRelu(cnrtQueue_t queue, cnrtDim3_t grid,
                    const void *input, void *out, void *workspace,
                    UnaryLayout layout, bool needs_snapshot);

} // namespace infini::ops::cambricon
