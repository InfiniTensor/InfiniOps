#include "../training_backend.h"
#include "../../../common/cuda_style/gated_delta_rule/plan.h"
#include "../../../common/cuda_style/gated_delta_rule/scan.cuh"

namespace infini::ops::dtk_delta {
namespace gd = cuda_style::gated_delta;
namespace {
struct Native {
  using Stream = cudaStream_t;
  using Scalar = __nv_bfloat16;
  __device__ static float shuffle_xor(float x, int delta) {
    return __shfl_xor(x, delta, gd::warp);
  }
  __device__ static float load(const void *p, int i) {
    return __bfloat162float(static_cast<const Scalar *>(p)[i]);
  }
  __device__ static void store(void *p, int i, float value) {
    static_cast<Scalar *>(p)[i] = __float2bfloat16(value);
  }
  static void check() {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};

#if defined(INFINIOPS_DTK_DELTA_GFX936)
// A swizzle preserves the upper lane bits. Keep all five XOR stages of
// gd::sum inside each 32-lane subgroup of the physical wave.
template<int Delta>
__device__ float exchange(float v) {
#if defined(__gfx936__)
  return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (Delta << 10) | 31));
#else
  return Native::shuffle_xor(v, Delta);
#endif
}

__device__ float reduce(float v) {
  v += exchange<16>(v);
  v += exchange<8>(v);
  v += exchange<4>(v);
  v += exchange<2>(v);
  v += exchange<1>(v);
  return v;
}

struct alignas(4) Pair { Native::Scalar data[2]; };

// Share Q, K and gates across adjacent value columns. Load a small group
// of tokens together, but keep the FP32 recurrence strictly sequential.
__global__ void forward_pairs(gd::Shape s, gd::Inputs x, void *__restrict__ out) {
#pragma clang fp contract(off)
  constexpr int width = 128, items = width / gd::warp, steps = 4;
  const int lane = threadIdx.x % gd::warp;
  const int col = (blockIdx.x * gd::tile + threadIdx.x / gd::warp) * 2;
  const int first = blockIdx.z * s.length * s.heads + blockIdx.y;
  const float scale = rsqrtf(float(width));
  float state[2][items] = {};
  for (int base = 0; base < s.length; base += steps) {
    float key[steps][items], query[steps][items], gate[steps], beta[steps];
    Pair values[steps];
#pragma unroll
    for (int t = 0; t < steps; ++t) {
      // Redirect incomplete loads to a valid row. Only live tokens execute.
      const int row = first + (base + t < s.length ? base + t : base) * s.heads;
      gate[t] = x.g[row];
      beta[t] = x.beta[row];
      const auto *src = static_cast<const Native::Scalar *>(x.v) + row * width + col;
      __builtin_memcpy(&values[t], src, sizeof(Pair));
#pragma unroll
      for (int i = 0; i < items; ++i) {
        const int index = row * width + i * gd::warp + lane;
        key[t][i] = Native::load(x.k, index);
        query[t][i] = Native::load(x.q, index);
      }
    }
#pragma unroll
    for (int t = 0; t < steps; ++t) {
      if (base + t >= s.length) break;
      const int row = first + (base + t) * s.heads;
      const float decay = expf(gate[t]);
      Pair result;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        // gfx936 scan rounds each dot product term before addition. The
        // state update and output projection instead use fused multiply-add.
        float dot = 0;
#pragma unroll
        for (int i = 0; i < items; ++i) {
          state[c][i] *= decay;
          dot += state[c][i] * key[t][i];
        }
        const float u = beta[t] * (float(values[t].data[c]) - reduce(dot));
        float y = 0;
#pragma unroll
        for (int i = 0; i < items; ++i) {
          state[c][i] = fmaf(key[t][i], u, state[c][i]);
          y = fmaf(query[t][i], state[c][i], y);
        }
        result.data[c] = __float2bfloat16(reduce(y) * scale);
      }
      if (lane == 0) {
        auto *dst = static_cast<Native::Scalar *>(out) + row * width + col;
        __builtin_memcpy(dst, &result, sizeof(Pair));
      }
    }
  }
}
#endif

void submit(gd::Shape s, gd::Inputs x, void *out, const void *dy, gd::Gradients grad,
            void *workspace, void *stream) {
#if defined(INFINIOPS_DTK_DELTA_GFX936)
  // Smaller grids or short scans do not amortize the four-token loads.
  if (!dy && s.key == 128 && s.value == 128 && s.length >= 64 && s.heads >= 48) {
    const dim3 blocks(s.value / (2 * gd::tile), s.heads, s.batch);
    forward_pairs<<<blocks, gd::threads, 0, static_cast<Native::Stream>(stream)>>>(s, x, out);
    Native::check();
    return;
  }
#endif
  gd::launch<Native>(s,x,out,dy,grad,workspace,stream);
}

struct Backend : hygon_training::Backend {
  static constexpr auto launch = &submit;
  static Support supports_device(const Context &ctx) {
    if (ctx.device.type() != device || !current(ctx))
      return Support::No("gated delta needs the active DTK device");
    return Support::Yes();
  }
};
struct hygon_dtk_gated_delta_rule final {
  static void publish(sdk::Registry &r);
};

void hygon_dtk_gated_delta_rule::publish(sdk::Registry &r) {
  gd::add<gd::Forward, Backend>(r, "hygon.dtk.gated_delta_rule");
  gd::add<gd::Backward, Backend>(r, "hygon.dtk.gated_delta_rule_backward");
}
} // namespace
} // namespace infini::ops::dtk_delta

using hygon_dtk_gated_delta_rule = infini::ops::dtk_delta::hygon_dtk_gated_delta_rule;
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_gated_delta_rule)
