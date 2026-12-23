#pragma once
#include <cnrt.h>
#include <cstddef>

namespace infini::ops::cambricon {

// Rank-two views with contiguous row segments, including a broadcast row.
// The launch owns its strides. Rebinding supplies only the live addresses.
struct Rows {
  std::size_t count, width;
  std::ptrdiff_t out, lhs, rhs;
};

template <class T>
void multiply_rows(cnrtQueue_t, cnrtDim3_t, Rows, const void *, const void *, void *);
template <class T>
void fill_rows(cnrtQueue_t, cnrtDim3_t, Rows, const void *, double, void *);
template <class T>
void gelu_rows(cnrtQueue_t, cnrtDim3_t, Rows, const void *, void *, bool);
} // namespace infini::ops::cambricon
