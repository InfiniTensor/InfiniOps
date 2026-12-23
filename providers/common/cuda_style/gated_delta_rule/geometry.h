#pragma once
#include <cstddef>

namespace infini::ops::cuda_style::gated_delta {
struct Shape {
  int batch, length, heads, key, value, window;
};
constexpr int tile = 4; // one 32-lane subgroup per value column
struct Inputs {
  const void *q, *k, *v;
  const float *g, *beta;
};
struct Gradients {
  void *dq, *dk, *dv;
  float *dg, *dbeta;
};
// Store one checkpoint per window and replay a single window at a time.
struct Workspace {
  std::size_t state, checkpoints, replay, adjoint, reduction;
  int windows;
  explicit Workspace(Shape s)
      : state(std::size_t(s.batch)*s.heads*s.value*s.key),
        checkpoints(state*((s.length-1)/s.window)), replay(state*s.window),
        adjoint(s.length > s.window ? state : 0),
        reduction(std::size_t(s.window)*s.batch*s.heads*(s.value/tile)*(2*s.key+2)),
        windows(1+(s.length-1)/s.window) {}
  std::size_t bytes() const {
    return sizeof(float)*(checkpoints + replay + adjoint + reduction);
  }
};

using Launch = void(Shape, Inputs, void *out, const void *grad_out,
                    Gradients, void *workspace, void *stream);
} // namespace infini::ops::cuda_style::gated_delta
