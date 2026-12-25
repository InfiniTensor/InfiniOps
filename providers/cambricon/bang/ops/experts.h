#pragma once
#include "inference.h"

struct BangExperts {
  BangArray input, output, ids, weights, w13, w2, bias1, bias2;
  BangArray gate[4], up[4], down[4];
  int experts, inner;
};

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void expert_projection(BangExperts a) {
  __nram__ float result[2048], act[2048];
  const int width = a.input.shape[1], k = a.ids.shape[1];
  const auto type = a.input.type;
  const bool separate = !a.w13.rank;
  // Delay writes until the last route so that output may alias the input.
  for (int t = taskId; t < a.input.shape[0]; t += taskDim) {
    for (int i = 0; i < width; ++i) result[i] = 0;
    for (int j = 0; j < k; ++j) {
      const int e = integer(a.ids, t*k+j);
      if (e < 0 || e >= a.experts) continue;
      const float weight = load(a.weights, t*k+j);
      for (int m = 0; m < a.inner; ++m) {
        const int f = e*2*a.inner+m;
        float gate = 0, up = 0;
        for (int i = 0; i < width; ++i) {
          const float x = load(a.input, t*width+i);
          if (separate) {
            gate += x*load(a.gate[e], m*width+i);
            up += x*load(a.up[e], m*width+i);
          } else {
            gate += x*load(a.w13, f*width+i);
            up += x*load(a.w13, (f+a.inner)*width+i);
          }
        }
        if (a.bias1.data) {
          gate += load(a.bias1, f);
          up += load(a.bias1, f+a.inner);
        }
        gate = round_storage(gate, type);
        up = round_storage(up, type);
        const float y = gate*logistic(gate)*up;
        act[m] = round_storage(separate ? y*weight : y, type);
      }
      for (int i = 0; i < width; ++i) {
        const int f = e*width+i;
        float dot = 0;
        for (int m = 0; m < a.inner; ++m) {
          const float w = separate ? load(a.down[e], i*a.inner+m) : load(a.w2, f*a.inner+m);
          dot += w*act[m];
        }
        if (a.bias2.data) dot += load(a.bias2, f);
        result[i] += separate ? dot : round_storage(dot, type)*weight;
      }
    }
    for (int i = 0; i < width; ++i) store(a.output, t*width+i, result[i]);
  }
}
} // namespace
#endif
