#pragma once
#include "logical.h"

namespace {
__device__ double phase_value(const Floating &x, Size i) {
  return x.storage == Floating::F64 ? x.at<double>(i) : double(x.read(i));
}
template<class T>
__device__ void rotate_pair(Floating x, Floating y, Size i, Size j, T c, T s) {
  const T a = T(phase_value(x, i)), b = T(phase_value(x, j));
  if (y.storage == Floating::F64) {
    y.at<double>(i) = a * c - b * s;
    y.at<double>(j) = b * c + a * s;
  } else {
    y.write(i, a * c - b * s);
    y.write(j, b * c + a * s);
  }
}
} // namespace
