#pragma once
#include "../sequence/device.h"
#include "../../workspace.h"

namespace {
// Matrix lists are bound at execution. Pack a bounded number of descriptors
// per launch, never addresses of host-side list containers.
struct Matrices {
  Floating gate, up, down;
};
template<class C>
inline void check_projection_workspace(const Context &ctx, const typename C::Args &a,
                                       Size bytes, Size alignment) {
  if (!bytes) return;
  C::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
    if (t.numel()) provider_detail::check_workspace(ctx, bytes, alignment, {&t});
  });
}
struct MatrixBatch {
  Matrices entries[8];
};
__global__ void bind_experts(MatrixBatch batch, Matrices *dst, Size count) {
  if (threadIdx.x < count) dst[threadIdx.x] = batch.entries[threadIdx.x];
}

struct Projection {
  Floating hidden, packed, down, b1, b2, weights, out;
  View ids;
  Size experts, middle;
  const Matrices *list;
};

__global__ void project_up(Projection p, float *act) {
  const Size h = p.hidden.sizes[1], m = p.middle;
  for (Size i = worker(); i < p.ids.count * m; i += workers()) {
    const Size route = i / m, j = i % m, token = route / p.ids.sizes[1];
    const Size e = Size(p.ids.at<int32_t>(route));
    if (e >= p.experts) continue;
    const Size g = e * 2 * m + j;
    float gate = 0, up = 0;
    for (Size k = 0; k < h; ++k) {
      const float x = p.hidden.read(token * h + k);
      gate += x * (p.list ? p.list[e].gate.read(j * h + k) : p.packed.read(g * h + k));
      up += x * (p.list ? p.list[e].up.read(j * h + k) : p.packed.read((g + m) * h + k));
    }
    if (!p.list) {
      gate = p.hidden.rounded(gate + p.b1.read(g));
      up = p.hidden.rounded(up + p.b1.read(g + m));
    }
    const float y = up * (gate / (1.f + expf(-gate)));
    act[i] = p.hidden.rounded(p.list ? y * p.weights.read(route) : y);
  }
}

__global__ void project_down(Projection p, const float *act) {
  const Size h = p.hidden.sizes[1], m = p.middle, k = p.ids.sizes[1];
  for (Size i = worker(); i < p.out.count; i += workers()) {
    float value = 0;
    for (Size r = 0; r < k; ++r) {
      const Size route = (i / h) * k + r, e = Size(p.ids.at<int32_t>(route));
      if (e >= p.experts) continue;
      const Size j = i % h;
      float dot = 0;
      for (Size t = 0; t < m; ++t) {
        const float w = p.list ? p.list[e].down.read(j * m + t) : p.down.read((e * h + j) * m + t);
        dot += act[route * m + t] * w;
      }
      value += p.list ? dot : p.weights.read(route) * p.out.rounded(dot + p.b2.read(e * h + j));
    }
    p.out.write(i, value);
  }
}

inline bool fits(Size pairs, Size width, Size count = 0) {
  return count <= SIZE_MAX / sizeof(Matrices) &&
         pairs <= (SIZE_MAX - count * sizeof(Matrices)) / sizeof(float) / width;
}

inline void project(Stream stream, const Projection &p, float *act) {
  if (!p.out.count) return;
  // Read all hidden rows before writing output, including exact in-place calls.
  project_up<<<blocks(p.ids.count * p.middle), 256, 0, stream>>>(p, act);
  check_launch();
  project_down<<<blocks(p.out.count), 256, 0, stream>>>(p, act);
  check_launch();
}
} // namespace
