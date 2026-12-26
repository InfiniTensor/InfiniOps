#pragma once
#include <cnrt.h>
#include <cstddef>

namespace infini::ops::cambricon {
struct GateLayout {
  int rows, width;
  std::size_t gate, up, dy, out, dup;
};
cnrtRet_t launch_gated_activation(cnrtQueue_t, cnrtDim3_t, GateLayout, bool gelu,
                                  const void *gate, const void *up, const void *dy,
                                  void *out, void *dup);
} // namespace infini::ops::cambricon
