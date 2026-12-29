#pragma once

#include "base/qsa_common.h"

namespace infini::ops::qsa_sparse_paged_attention {

using namespace qsa;

__device__ inline int physical(const int* row, int j) {
  return row[j / kGroup < row[kCountSlot] / kGroup ? j / kGroup : kTailSlot] +
         j % kGroup;
}

struct LogicalPages {
  const int* table;

  const int* requests;

  int batch, stride, blocks, page, width;

  __device__ int resolve(int t, int token) const {
    int b = requests[t];
    if (b < 0 || b >= batch || token < 0 || token / page >= stride) return -1;
    int block = table[size_t(b) * stride + token / page];
    return block >= 0 && block < blocks ? block * page + token % page : -1;
  }
};

template <typename B, int MaxSplits>
__device__ inline void merge_impl(const float* partial, int splits, B* output) {
  int head = blockIdx.x, i = threadIdx.x;
  const float* p = partial + head * splits * kPartialWidth;
  __shared__ float weights[MaxSplits];
  if (i < splits) {
    float m = -INFINITY;
    for (int j = 0; j < splits; ++j)
      m = fmaxf(m, p[j * kPartialWidth + kHeadDim]);
    weights[i] =
        m == -INFINITY ? 0.f : __expf(p[i * kPartialWidth + kHeadDim] - m);
  }
  __syncthreads();
  float a = 0, b = 0;
  for (int j = 0; j < splits; ++j) {
    a += weights[j] * p[j * kPartialWidth + i];
    b += weights[j] * p[j * kPartialWidth + kHeadDim + 1];
  }
  output[head * kHeadDim + i] = B(b > 0 ? a / b : 0.f);
}

}  // namespace infini::ops::qsa_sparse_paged_attention
