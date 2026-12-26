#include <mcr/mc_runtime.h>
#define INFINIOPS_MACA_VIEW
#include "../../../../../common/gpu/sequence/delta.h"
#include <infini/ops/contracts/chunk_gated_delta_rule.h>

namespace {
// Reproduce block_sum's 64,32,...,1 tree. The shared-memory version rounds
// every product before the first addition. Broadcast lane zero's result.
__device__ inline float row_dot(const float *x, const float *y) {
  float p[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) p[i] = __fmul_rn(x[i], y[i]);
  float sum = (p[0] + p[2]) + (p[1] + p[3]);
#pragma unroll
  for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(~0ULL, sum, d, 32);
  return __shfl_sync(~0ULL, sum, 0, 32);
}

__device__ inline float gate(const Floating &x, Size i) {
  if (x.storage == Floating::F32) return static_cast<const float *>(x.ptr)[i];
  if (x.storage == Floating::BF16) return float(static_cast<const BFloat *>(x.ptr)[i]);
  return float(static_cast<const __half *>(x.ptr)[i]);
}

// Four rows of the same head share the same request, including on a
// packed short tail. Each subgroup owns its entire row across all tokens.
constexpr unsigned rows_per_block = 4;
template<bool Full>
__global__ void row_scan(StatePool slots, const BFloat *q, const BFloat *k, const BFloat *v,
                         Floating g, Floating beta, BFloat *out, Size keys, Size heads,
                         Size dv, Size dk, bool normalize) {
  const Size D = Full ? 128 : dk;
  const unsigned lane = threadIdx.x % 32;
  const Size width = heads * dv;
  for (Size tile = blockIdx.x; tile < slots.requests * (width / rows_per_block);
       tile += gridDim.x) {
    const Size row = tile * rows_per_block + threadIdx.x / 32;
    Size src, dst, begin, end;
    if (!slots.resolve(row / width, src, dst, begin, end)) continue;
    const Size head = row / dv % heads, key = head / (heads / keys);
    const Size offset = row % width * D + lane;
    // Keep the zero-padded lanes live for D<128. Nonfinite gates
    // can turn their working states into NaNs in the original scan.
    float s[4] = {};
#pragma unroll
    for (int i = 0; i < (Full ? 4 : 2); ++i) if (32 * i < D)
      s[i] = float(static_cast<const BFloat *>(slots.state.ptr)[src * width * D + offset + 32 * i]);
    for (Size t = begin; t < end; ++t) {
      const Size p = (t * keys + key) * D + lane;
      const Size h = t * heads + head, ix = h * dv + row % dv;
      float a[4] = {}, b[4] = {};
#pragma unroll
      for (int i = 0; i < (Full ? 4 : 2); ++i) if (32 * i < D) {
        a[i] = float(q[p + 32 * i]);
        b[i] = float(k[p + 32 * i]);
      }
      const float decay = expf(gate(g, h)), weight = gate(beta, h);
      // Only the writing lane loads V, so exact V/out alias is safe.
      const float value = __shfl_sync(~0ULL, lane ? 0.f : float(v[ix]), 0, 32);
      if (normalize) {
        const float qa = sqrtf(row_dot(a, a) + 1.e-6f);
        const float kb = sqrtf(row_dot(b, b) + 1.e-6f);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          a[i] /= qa;
          b[i] /= kb;
        }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) s[i] *= decay;
      const float delta = weight * (value - row_dot(s, b));
#pragma unroll
      for (int i = 0; i < 4; ++i) s[i] += delta * b[i];
      const float result = row_dot(s, a);
      if (!lane) out[ix] = BFloat(result / sqrtf(float(D)));
    }
#pragma unroll
    for (int i = 0; i < (Full ? 4 : 2); ++i) if (32 * i < D)
      static_cast<BFloat *>(slots.destination.ptr)[dst * width * D + offset + 32 * i] = BFloat(s[i]);
  }
}

struct Native final : DeltaBase<contracts::ChunkGatedDeltaRule> {
  template<bool Full>
  static void launch(const Context &ctx, const Args &a, const Attrs &v, const StatePool &slots) {
    const Size tiles = slots.requests * a.v.size(2) * (a.v.size(3) / rows_per_block);
    if (!tiles) return;
    row_scan<Full><<<unsigned(std::min<Size>(tiles, 65535)), 32 * rows_per_block, 0,
                     static_cast<Stream>(ctx.stream)>>>(
        slots, static_cast<const BFloat *>(a.q.data()), static_cast<const BFloat *>(a.k.data()),
        static_cast<const BFloat *>(a.v.data()), Floating(a.g), Floating(a.beta),
        static_cast<BFloat *>(const_cast<void *>(a.out.data())), a.q.size(2), a.v.size(2),
        a.v.size(3), a.q.size(3), v.use_qk_l2norm);
    check_launch();
  }

  static bool width(Size d) { return d == 32 || d == 64 || d == 128; }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto dk = a.q.size(3), dv = a.v.size(3);
    if (a.q.dtype() != DataType::kBFloat16 || !width(dk) || !width(dv) ||
        !a.q.IsContiguous() || !a.k.IsContiguous() || !a.v.IsContiguous() ||
        !a.g.IsContiguous() || !a.beta.IsContiguous() || !a.out.IsContiguous() ||
        !a.initial_state.IsContiguous() || (a.final_state && !a.final_state->IsContiguous()))
      return run(ctx, a, v, IndexView(a.cu_seqlens));
    const auto slots = pool(a.q, a.initial_state, a.final_state, IndexView(a.cu_seqlens),
                            IndexView(a.initial_state_indices), IndexView(a.final_state_indices));
    if (dk == 128) launch<true>(ctx, a, v, slots);
    else launch<false>(ctx, a, v, slots);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
