#include <cuda_runtime.h>
#include "../../../../../common/gpu/sequence/chunk_gated_delta_rule.h"

namespace {
// Dense separate-state calls can index the full row directly. Keep the
// original 128-lane reduction tree, including its barriers and FP32 state.
__global__ void dense_chunk(const BFloat *q, const BFloat *k, const BFloat *v,
                            const float *g, const float *beta, const BFloat *initial,
                            BFloat *out, BFloat *final, Size length, Size group, Size dk) {
  __shared__ float tmp[lanes];
  const Size j = threadIdx.x;
  const Size head = blockIdx.y;
  const Size heads = gridDim.y;
  const Size col = blockIdx.x;
  const Size dv = gridDim.x;
  const Size offset = ((blockIdx.z * heads + head) * dv + col) * dk + j;
  float s = j < dk ? float(initial[offset]) : 0.f;
  for (Size t = 0; t < length; ++t) {
    const Size h = (blockIdx.z * length + t) * heads + head;
    const Size p = (h / group) * dk + j;
    const Size ix = h * dv + col;
    const float a = j < dk ? float(q[p]) : 0.f;
    const float b = j < dk ? float(k[p]) : 0.f;
    s *= expf(g[h]);
    const float dot = block_sum(s * b, tmp);
    s += beta[h] * (float(v[ix]) - dot) * b;
    const float output = block_sum(s * a, tmp);
    if (!j) out[ix] = BFloat(output / sqrtf(float(dk)));
  }
  if (j < dk) final[offset] = BFloat(s);
}

struct Chunk final : DeltaBase<contracts::ChunkGatedDeltaRule> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const bool dense = !a.cu_seqlens && !a.initial_state_indices && a.final_state && !v.use_qk_l2norm &&
        a.q.dtype() == DataType::kBFloat16 && a.g.dtype() == DataType::kFloat32 &&
        (a.q.size(3) == 64 || a.q.size(3) == lanes) && a.v.size(3) <= lanes &&
        a.q.size(0) && a.q.size(0) <= 65535 &&
        a.v.size(2) <= 65535 && a.q.IsContiguous() && a.k.IsContiguous() &&
        a.v.IsContiguous() && a.out.IsContiguous() && a.g.IsContiguous() &&
        a.beta.IsContiguous() && a.initial_state.IsContiguous() && a.final_state->IsContiguous() &&
        a.out.data() != a.v.data() && a.initial_state.data() != a.final_state->data();
    if (!dense) {
      run(ctx, a, v, IndexView(a.cu_seqlens));
      return;
    }
    const dim3 grid(a.v.size(3), a.v.size(2), a.q.size(0));
    dense_chunk<<<grid, lanes, 0, static_cast<Stream>(ctx.stream)>>>(
        static_cast<const BFloat *>(a.q.data()), static_cast<const BFloat *>(a.k.data()),
        static_cast<const BFloat *>(a.v.data()), static_cast<const float *>(a.g.data()),
        static_cast<const float *>(a.beta.data()), static_cast<const BFloat *>(a.initial_state.data()),
        static_cast<BFloat *>(const_cast<void *>(a.out.data())),
        static_cast<BFloat *>(const_cast<void *>(a.final_state->data())),
        a.q.size(1), a.v.size(2) / a.q.size(2), a.q.size(3));
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Chunk)
