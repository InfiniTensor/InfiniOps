#pragma once
#include "inference.h"

struct BangRoute {
  BangArray logits, bias, padding, weights, ids, tokens, shared;
  int shared_id;
  float cap, floor_sum, factor;
  bool sigmoid, normalize;
};

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void route(BangRoute a) {
  __nram__ float probability[1024], score[1024];
  const int n = a.logits.shape[0], e = a.logits.shape[1], stride = a.weights.shape[1];
  const int k = stride - int(a.shared.data != nullptr);
  for (int t = taskId; t < n; t += taskDim) {
    const bool masked = a.padding.data && flag(a.padding, t);
    float peak = -INFINITY;
    for (int j = 0; j < e; ++j) {
      const float x = load(a.logits, t*e+j);
      probability[j] = a.cap > 0.f ? a.cap*tanhf(x/a.cap) : x;
      peak = fmaxf(peak, probability[j]);
    }
    float sum = 0.f;
    if (!a.sigmoid) {
      for (int j = 0; j < e; ++j) {
        probability[j] = expf(probability[j] - peak);
        sum += probability[j];
      }
    }
    for (int j = 0; j < e; ++j) {
      const float p = a.sigmoid ? logistic(probability[j]) : probability[j]/sum;
      probability[j] = (p >= 0 && p <= 1.f) ? p : 0.f;
      score[j] = probability[j] + (a.bias.data ? load(a.bias, j) : 0.f);
    }
    float total = 0.f;
    for (int j = 0; j < k; ++j) {
      int winner = 0;
      for (int l = 1; l < e; ++l)
        if (score[l] > score[winner]) winner = l;
      score[winner] = -INFINITY;
      write_id(a.ids, t*stride+j, masked ? -1 : winner);
      write_id(a.tokens, t*stride+j, j*n+t);
      total += probability[winner];
      store(a.weights, t*stride+j, probability[winner]);
    }
    const float den = a.normalize && fmaxf(total, a.floor_sum) > 0 ? fmaxf(total, a.floor_sum) : 1.f;
    for (int j = 0; j < k; ++j) {
      const int dst = t*stride+j;
      store(a.weights, dst, load(a.weights, dst) / den * a.factor);
    }
    if (a.shared.data) {
      write_id(a.ids, t*stride+k, masked ? -1 : a.shared_id);
      write_id(a.tokens, t*stride+k, k*n+t);
      store(a.weights, t*stride+k, masked ? 0.f : logistic(load(a.shared, t)));
    }
  }
}
} // namespace
#endif
