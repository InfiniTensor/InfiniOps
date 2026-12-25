#pragma once
#include "inference.h"

struct BangSequence {
  BangArray initial_ids, final_ids, boundaries;
  int requests, tokens, slots;
};

#ifdef INFINIOPS_BANG_DEVICE
namespace {
struct Window { int source, dest, first, last; };
__mlu_func__ bool bounds(const BangSequence &a, int b, Window &w) {
  w.source = a.initial_ids.data ? read_index(a.initial_ids, b, a.slots) : b;
  w.dest = a.final_ids.data ? read_index(a.final_ids, b, a.slots) : b;
  if (w.source < 0 || w.source >= a.slots || w.dest < 0) return false;
  if (a.boundaries.data) {
    w.first = read_index(a.boundaries, b, a.tokens+1);
    w.last = read_index(a.boundaries, b+1, a.tokens+1);
    return w.first >= 0 && w.last >= w.first;
  }
  w.first = b*a.tokens;
  w.last = w.first + a.tokens;
  return true;
}

__mlu_func__ void causal_filter(const BangSequence &s, const BangArray &input,
    const BangArray &weight, const BangArray &bias, const BangArray &state,
    const BangArray &final_state, const BangArray &out, int dilation) {
  const int channels = input.shape[2], taps = weight.shape[2], width = state.shape[2];
  for (int lane = taskId; lane < s.requests*channels; lane += taskDim) {
    Window w;
    if (!bounds(s, lane/channels, w)) continue;
    const int c = lane%channels;
    const int src = (w.source*channels+c)*width, dest = (w.dest*channels+c)*width;
    for (int t = w.first; t < w.last; ++t) {
      float sum = bias.data ? load(bias, c) : 0.f;
      for (int j = 0; j < taps; ++j) {
        const int index = t - width + j*dilation;
        const float x = index < w.first ? load(state, src+width+index-w.first)
                                       : load(input, index*channels+c);
        sum += x * load(weight, c*taps+j);
      }
      store(out, t*channels+c, sum);
    }
    // Process the history in increasing order to allow exact slot aliasing.
    for (int j = 0; j < width; ++j) {
      const int index = w.last - width + j;
      const float x = index < w.first ? load(state, src+width+index-w.first)
                                     : load(input, index*channels+c);
      store(final_state, dest+j, x);
    }
  }
}

__mlu_func__ void delta(const BangSequence &s, const BangArray &q, const BangArray &k,
    const BangArray &v, const BangArray &g, const BangArray &beta, const BangArray &initial,
    const BangArray &final_state, const BangArray &out, bool normalize) {
  __nram__ float state[256], query[256], key[256];
  const int width = q.shape[3], heads = v.shape[2], kv = q.shape[2], values = v.shape[3];
  const int lanes = heads*values;
  // A single lane owns one row of the state for the whole request.
  for (int i = taskId; i < s.requests*lanes; i += taskDim) {
    Window w;
    if (!bounds(s, i/lanes, w)) continue;
    const int lane = i%lanes, h = lane / values;
    for (int j = 0; j < width; ++j) state[j] = load(initial, (w.source*lanes+lane)*width+j);
    for (int t = w.first; t < w.last; ++t) {
      const int base = (t*kv+h/(heads/kv))*width;
      const float decay = expf(load(g, t*heads+h));
      float qq = 0, kk = 0;
      for (int j = 0; j < width; ++j) {
        query[j] = load(q, base+j);
        key[j] = load(k, base+j);
        qq += query[j]*query[j];
        kk += key[j]*key[j];
      }
      const float nq = normalize ? 1.f/sqrtf(qq+1.e-6f) : 1.f;
      const float nk = normalize ? 1.f/sqrtf(kk+1.e-6f) : 1.f;
      float dot = 0;
      for (int j = 0; j < width; ++j) {
        state[j] *= decay;
        key[j] *= nk;
        dot += state[j]*key[j];
      }
      const int pos = t*lanes+lane;
      const float residual = load(beta, t*heads+h)*(load(v, pos)-dot);
      float result = 0;
      for (int j = 0; j < width; ++j) {
        state[j] += residual*key[j];
        result += state[j]*(query[j]*nq);
      }
      store(out, pos, result/sqrtf(float(width)));
    }
    for (int j = 0; j < width; ++j) store(final_state, (w.dest*lanes+lane)*width+j, state[j]);
  }
}
} // namespace
#endif
