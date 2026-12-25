#pragma once
#include "numeric.h"

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_func__ int integer(const BangArray &v, int i) {
  return static_cast<const int *>(v.data)[physical(v, i)];
}
__mlu_func__ void write_id(const BangArray &v, int i, int value) {
  int j = physical(v, i);
  int *words = static_cast<int *>(v.data);
  if (v.type == kBangI64) {
    words[2*j] = value;
    words[2*j + 1] = value < 0 ? -1 : 0;
  } else words[j] = value;
}
__mlu_func__ bool flag(const BangArray &v, int i) {
  return static_cast<const unsigned char *>(v.data)[physical(v, i)] != 0;
}
__mlu_func__ void copy_id(const BangArray &dst, int i, const BangArray &src, int j) {
  const int words = src.type == kBangI64 ? 2 : 1;
  const int d = physical(dst, i) * words, s = physical(src, j) * words;
  for (int x = 0; x < words; ++x)
    static_cast<int *>(dst.data)[d+x] = static_cast<const int *>(src.data)[s+x];
}
__mlu_func__ float logistic(float x) { return 1.f / (1.f + expf(-x)); }
} // namespace
#endif
