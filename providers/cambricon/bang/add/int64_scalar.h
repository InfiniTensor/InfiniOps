#pragma once
#include <cnrt.h>

struct Int64AddLayout {
  static constexpr int max_rank = 8;
  int rank, extent[max_rank], lhs[max_rank], rhs[max_rank];
};

void launch_cambricon_add_int64(const void *a, const void *b, void *out, Int64AddLayout layout,
                                int count, bool left_scalar, bool right_scalar, cnrtQueue_t queue);
