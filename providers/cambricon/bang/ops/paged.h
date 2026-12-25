#pragma once
#include "inference.h"

struct BangPaged {
  BangArray q, k, v, out, q_prefix, k_prefix, lengths, pages;
  int rows, batch, heads, page_count;
  float scale;
  int host_length[16], host_pages[128];
};

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void paged_attention(BangPaged a) {
  __nram__ float query[1024], result[1024];
  const int dim = a.k.shape[3], values = a.v.shape[3], groups = a.k.shape[2];
  const int page_size = a.k.shape[1];
  for (int i = taskId; i < a.rows*a.heads; i += taskDim) {
    const int row = i / a.heads, group = (i % a.heads)/(a.heads/groups);
    int b = row, count;
    if (a.q_prefix.data) {
      b = 0;
      while (b < a.batch && row >= integer(a.q_prefix, b+1)) ++b;
      if (b == a.batch) continue;
      count = integer(a.k_prefix, b+1)-integer(a.k_prefix, b);
      count -= integer(a.q_prefix, b+1)-row-1;
    } else count = a.lengths.data ? integer(a.lengths, b) : a.host_length[b];
    for (int d = 0; d < dim; ++d) query[d] = load(a.q, i*dim+d);
    for (int d = 0; d < values; ++d) result[d] = 0;
    float peak = -INFINITY, sum = 0;
    for (int t = 0; t < count && t/page_size < a.page_count; ++t) {
      const int index = b*a.page_count+t/page_size;
      const int p = a.pages.data ? integer(a.pages, index) : a.host_pages[index];
      if (p < 0 || p >= a.k.shape[0]) continue;
      const int at = (p*page_size+t%page_size)*groups + group;
      float score = 0;
      for (int d = 0; d < dim; ++d) score += query[d]*load(a.k, at*dim+d);
      score *= a.scale;
      const float next = fmaxf(peak, score);
      const float decay = expf(peak-next), weight = expf(score-next);
      sum = sum*decay + weight;
      for (int d = 0; d < values; ++d)
        result[d] = result[d]*decay + weight*load(a.v, at*values+d);
      peak = next;
    }
    for (int d = 0; d < values; ++d) store(a.out, i*values+d, sum > 0 ? result[d]/sum : 0.f);
  }
}
} // namespace
#endif
