#pragma once
#include "floating.h"

namespace {
// Compile-time storage for common homogeneous paths and mixed output types.
// A typed view has the same kernel argument footprint as the base view.
template<class T> struct TypedView : View {
  using View::View;
  __device__ float read(Size i, float missing = 0) const {
    return ptr ? float(at<T>(i)) : missing;
  }
  __device__ float rounded(float x) const { return float(T(x)); }
  __device__ void write(Size i, float x) const { at<T>(i) = T(x); }
};
} // namespace
