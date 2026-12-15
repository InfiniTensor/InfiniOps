#ifndef INFINI_OPS_MOORE_MAMBA_SELECTIVE_SCAN_KERNEL_H_
#define INFINI_OPS_MOORE_MAMBA_SELECTIVE_SCAN_KERNEL_H_

#include <cassert>
#include <cstdlib>

// clang-format off
#include "native/cuda/moore/polyfills.cuh"
// clang-format on

#include "native/cuda/moore/caster.cuh"
#include "native/cuda/moore/runtime_.h"
#include "native/cuda/ops/mamba_selective_scan/kernel.h"

namespace infini::ops {

// V5d: V5a warp scan with logical input/output tensors in vLLM
// time-contiguous layouts; all access is through the declared strides.
namespace mamba_warp_detail {
template <int Items>
__global__ void WarpHierarchicalScan16(
    float* out, const float* x, const float* dt, const float* b,
    const float* c, const float* a_log, const float* d, const float* gate,
    const float* bias, float* state, MambaScanLayout p) {
  constexpr unsigned Mask = 0xffffffffu;
  constexpr int Tile = 32 * Items;
  const int lane = threadIdx.x;
  const std::size_t ch = blockIdx.x;
  bool vector_bc = false;
  if constexpr (Items == 4) {
    vector_bc = p.length % 4 == 0 && p.strides[3][1] == 1 &&
                p.strides[4][1] == 1 && p.strides[3][2] % 4 == 0 &&
                p.strides[4][2] % 4 == 0;
  }
  for (std::size_t base = 0; base < p.length; base += Tile) {
    float xv[Items], delta[Items], y[Items];
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
      const auto t = base + lane * Items + i;
      xv[i] = 0.0f;
      delta[i] = 0.0f;
      y[i] = 0.0f;
      if (t < p.length) {
        xv[i] = x[t * p.strides[1][1] + ch * p.strides[1][2]];
        const float z = dt[t * p.strides[2][1] + ch * p.strides[2][2]] + bias[ch];
        delta[i] = z > 20.0f ? z : log1pf(expf(z));
      }
    }
    for (int n = 0; n < 16; ++n) {
      float a = 0.0f, initial = 0.0f;
      if (lane == 0) {
        a = -expf(a_log[ch * 16 + n]);
        initial = state[ch * 16 + n];
      }
      a = __shfl_sync(Mask, a, 0, 32);
      initial = __shfl_sync(Mask, initial, 0, 32);
      float av[Items], bv[Items];
      float b_items[Items];
      if constexpr (Items == 4) {
        if (vector_bc && base + lane * Items + Items <= p.length) {
          const auto b_offset = (base + lane * Items) * p.strides[3][1] +
                                n * p.strides[3][2];
          const float4 b4 = *reinterpret_cast<const float4*>(b + b_offset);
          b_items[0] = b4.x; b_items[1] = b4.y;
          b_items[2] = b4.z; b_items[3] = b4.w;
        } else {
          #pragma unroll
          for (int i = 0; i < Items; ++i) {
            const auto t = base + lane * Items + i;
            b_items[i] = t < p.length
                ? b[t * p.strides[3][1] + n * p.strides[3][2]] : 0.0f;
          }
        }
      }
      float aggregate_a = 1.0f, aggregate_b = 0.0f;
      #pragma unroll
      for (int i = 0; i < Items; ++i) {
        const auto t = base + lane * Items + i;
        av[i] = 1.0f;
        bv[i] = 0.0f;
        if (t < p.length) {
          av[i] = expf(a * delta[i]);
          if constexpr (Items == 4)
            bv[i] = delta[i] * b_items[i] * xv[i];
          else
            bv[i] = delta[i] * b[t * p.strides[3][1] + n * p.strides[3][2]] * xv[i];
        }
        aggregate_b = av[i] * aggregate_b + bv[i];
        aggregate_a = av[i] * aggregate_a;
      }
      // Inclusive scan of lane aggregates, preserving affine composition order.
      #pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const float previous_a = __shfl_up_sync(Mask, aggregate_a, offset, 32);
        const float previous_b = __shfl_up_sync(Mask, aggregate_b, offset, 32);
        if (lane >= offset) {
          aggregate_b = aggregate_a * previous_b + aggregate_b;
          aggregate_a = aggregate_a * previous_a;
        }
      }
      const float prefix_a = __shfl_up_sync(Mask, aggregate_a, 1, 32);
      const float prefix_b = __shfl_up_sync(Mask, aggregate_b, 1, 32);
      float s = lane == 0 ? initial : prefix_a * initial + prefix_b;
      float c_items[Items];
      if constexpr (Items == 4) {
        if (vector_bc && base + lane * Items + Items <= p.length) {
          const auto c_offset = (base + lane * Items) * p.strides[4][1] +
                                n * p.strides[4][2];
          const float4 c4 = *reinterpret_cast<const float4*>(c + c_offset);
          c_items[0] = c4.x; c_items[1] = c4.y;
          c_items[2] = c4.z; c_items[3] = c4.w;
        } else {
          #pragma unroll
          for (int i = 0; i < Items; ++i) {
            const auto t = base + lane * Items + i;
            c_items[i] = t < p.length
                ? c[t * p.strides[4][1] + n * p.strides[4][2]] : 0.0f;
          }
        }
      }
      #pragma unroll
      for (int i = 0; i < Items; ++i) {
        const auto t = base + lane * Items + i;
        s = av[i] * s + bv[i];
        if (t < p.length) {
          if constexpr (Items == 4)
            y[i] += s * c_items[i];
          else
            y[i] += s * c[t * p.strides[4][1] + n * p.strides[4][2]];
        }
      }
      // Identity-padded lanes also propagate the last valid state.
      if (lane == 31) state[ch * 16 + n] = s;
    }
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
      const auto t = base + lane * Items + i;
      if (t < p.length) {
        y[i] += xv[i] * d[ch];
        const float g = gate[t * p.strides[7][1] + ch * p.strides[7][2]];
        out[t * p.strides[0][1] + ch * p.strides[0][2]] = y[i] * (g / (1.0f + expf(-g)));
      }
    }
    // Make lane 31's state writes visible to lane 0 before the next chunk.
    __syncwarp(Mask);
  }
}

// V8 experiment: split one channel's 16 state recurrences across two warps.
// Each warp retains the existing time-lane affine scan and owns eight states;
// shared memory combines the two partial C projections before the output.
template <int Items>
__global__ void WarpHierarchicalScan16x2(
    float* out, const float* x, const float* dt, const float* b,
    const float* c, const float* a_log, const float* d, const float* gate,
    const float* bias, float* state, MambaScanLayout p) {
  constexpr unsigned Mask = 0xffffffffu;
  constexpr int Tile = 32 * Items;
  const int lane = threadIdx.x & 31;
  const int warp = (threadIdx.x >> 5) & 1;
  const int channel_in_cta = threadIdx.x >> 6;
  const std::size_t ch = static_cast<std::size_t>(blockIdx.x) * 2 + channel_in_cta;
  if (ch >= p.channels) return;
  __shared__ float partial_y[2][2][Items][32];
  bool vector_bc = false;
  if constexpr (Items == 4) {
    vector_bc = p.length % 4 == 0 && p.strides[3][1] == 1 &&
                p.strides[4][1] == 1 && p.strides[3][2] % 4 == 0 &&
                p.strides[4][2] % 4 == 0;
  }
  for (std::size_t base = 0; base < p.length; base += Tile) {
    float xv[Items], delta[Items], y[Items];
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
      const auto t = base + lane * Items + i;
      xv[i] = 0.0f;
      delta[i] = 0.0f;
      y[i] = 0.0f;
      if (t < p.length) {
        xv[i] = x[t * p.strides[1][1] + ch * p.strides[1][2]];
        const float z = dt[t * p.strides[2][1] + ch * p.strides[2][2]] + bias[ch];
        delta[i] = z > 20.0f ? z : log1pf(expf(z));
      }
    }
    for (int n = warp * 8; n < warp * 8 + 8; ++n) {
      float a = 0.0f, initial = 0.0f;
      if (lane == 0) {
        a = -expf(a_log[ch * 16 + n]);
        initial = state[ch * 16 + n];
      }
      a = __shfl_sync(Mask, a, 0, 32);
      initial = __shfl_sync(Mask, initial, 0, 32);
      float av[Items], bv[Items];
      float b_items[Items];
      if constexpr (Items == 4) {
        if (vector_bc && base + lane * Items + Items <= p.length) {
          const auto b_offset = (base + lane * Items) * p.strides[3][1] +
                                n * p.strides[3][2];
          const float4 b4 = *reinterpret_cast<const float4*>(b + b_offset);
          b_items[0] = b4.x; b_items[1] = b4.y;
          b_items[2] = b4.z; b_items[3] = b4.w;
        } else {
          #pragma unroll
          for (int i = 0; i < Items; ++i) {
            const auto t = base + lane * Items + i;
            b_items[i] = t < p.length
                ? b[t * p.strides[3][1] + n * p.strides[3][2]] : 0.0f;
          }
        }
      }
      float aggregate_a = 1.0f, aggregate_b = 0.0f;
      #pragma unroll
      for (int i = 0; i < Items; ++i) {
        const auto t = base + lane * Items + i;
        av[i] = 1.0f;
        bv[i] = 0.0f;
        if (t < p.length) {
          av[i] = expf(a * delta[i]);
          if constexpr (Items == 4)
            bv[i] = delta[i] * b_items[i] * xv[i];
          else
            bv[i] = delta[i] * b[t * p.strides[3][1] + n * p.strides[3][2]] * xv[i];
        }
        aggregate_b = av[i] * aggregate_b + bv[i];
        aggregate_a = av[i] * aggregate_a;
      }
      #pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1) {
        const float previous_a = __shfl_up_sync(Mask, aggregate_a, offset, 32);
        const float previous_b = __shfl_up_sync(Mask, aggregate_b, offset, 32);
        if (lane >= offset) {
          aggregate_b = aggregate_a * previous_b + aggregate_b;
          aggregate_a = aggregate_a * previous_a;
        }
      }
      const float prefix_a = __shfl_up_sync(Mask, aggregate_a, 1, 32);
      const float prefix_b = __shfl_up_sync(Mask, aggregate_b, 1, 32);
      float s = lane == 0 ? initial : prefix_a * initial + prefix_b;
      float c_items[Items];
      if constexpr (Items == 4) {
        if (vector_bc && base + lane * Items + Items <= p.length) {
          const auto c_offset = (base + lane * Items) * p.strides[4][1] +
                                n * p.strides[4][2];
          const float4 c4 = *reinterpret_cast<const float4*>(c + c_offset);
          c_items[0] = c4.x; c_items[1] = c4.y;
          c_items[2] = c4.z; c_items[3] = c4.w;
        } else {
          #pragma unroll
          for (int i = 0; i < Items; ++i) {
            const auto t = base + lane * Items + i;
            c_items[i] = t < p.length
                ? c[t * p.strides[4][1] + n * p.strides[4][2]] : 0.0f;
          }
        }
      }
      #pragma unroll
      for (int i = 0; i < Items; ++i) {
        const auto t = base + lane * Items + i;
        s = av[i] * s + bv[i];
        if (t < p.length) {
          if constexpr (Items == 4)
            y[i] += s * c_items[i];
          else
            y[i] += s * c[t * p.strides[4][1] + n * p.strides[4][2]];
        }
      }
      if (lane == 31) state[ch * 16 + n] = s;
    }
    // State channels are independent within one time tile; synchronize once
    // after the full state loop before the next tile can reload state.
    __syncwarp(Mask);
    #pragma unroll
    for (int i = 0; i < Items; ++i) partial_y[channel_in_cta][warp][i][lane] = y[i];
    __syncthreads();
    if (warp == 0) {
      #pragma unroll
      for (int i = 0; i < Items; ++i) {
        const auto t = base + lane * Items + i;
        if (t < p.length) {
          const float projected = partial_y[channel_in_cta][0][i][lane] + partial_y[channel_in_cta][1][i][lane] +
                                  xv[i] * d[ch];
          const float g = gate[t * p.strides[7][1] + ch * p.strides[7][2]];
          out[t * p.strides[0][1] + ch * p.strides[0][2]] =
              projected * (g / (1.0f + expf(-g)));
        }
      }
    }
    // Keep the CTA barrier only when a later tile reuses shared partial_y.
    if (base + Tile < p.length) __syncthreads();
  }
}
}  // namespace mamba_warp_detail


struct MambaScanMooreBackend : Runtime<Device::Type::kMoore> {
  static void LaunchWarpScan(Tensor out, const Tensor x, const Tensor dt,
                             const Tensor b, const Tensor c, const Tensor a_log,
                             const Tensor d, const Tensor gate, const Tensor bias,
                             Tensor state, MambaScanLayout p, void* raw_stream) {
    const auto stream = static_cast<musaStream_t>(raw_stream);
    const dim3 grid(static_cast<unsigned>(p.channels));
    const dim3 grid_two_channels(static_cast<unsigned>((p.channels + 1) / 2));
    #define V5A_LAUNCH(I) mamba_warp_detail::WarpHierarchicalScan16<I> \
      <<<grid, 32, 0, stream>>>(static_cast<float*>(out.data()), \
      static_cast<const float*>(x.data()), static_cast<const float*>(dt.data()), \
      static_cast<const float*>(b.data()), static_cast<const float*>(c.data()), \
      static_cast<const float*>(a_log.data()), static_cast<const float*>(d.data()), \
      static_cast<const float*>(gate.data()), static_cast<const float*>(bias.data()), \
      static_cast<float*>(state.data()), p)
    #define V8_LAUNCH(I) mamba_warp_detail::WarpHierarchicalScan16x2<I> \
      <<<grid_two_channels, 128, 0, stream>>>(static_cast<float*>(out.data()), \
      static_cast<const float*>(x.data()), static_cast<const float*>(dt.data()), \
      static_cast<const float*>(b.data()), static_cast<const float*>(c.data()), \
      static_cast<const float*>(a_log.data()), static_cast<const float*>(d.data()), \
      static_cast<const float*>(gate.data()), static_cast<const float*>(bias.data()), \
      static_cast<float*>(state.data()), p)
    const char* v8_long_env = std::getenv("INFINIOPS_PHASE12_V8_LONG");
    const bool enable_v8_long = v8_long_env != nullptr &&
        v8_long_env[0] == '1' && v8_long_env[1] == '\0';
    if (p.length == 128 && p.states == 16 && p.batch == 1) { V8_LAUNCH(4); }
    else if (enable_v8_long && p.states == 16 && p.batch == 1 &&
             p.length >= 256 && p.length <= 528 && p.length % 4 == 0) {
      V8_LAUNCH(4);
    }
    else if (p.length <= 64) { V5A_LAUNCH(2); }
    else if (p.length <= 128) { V5A_LAUNCH(4); }
    else { V5A_LAUNCH(8); }
    #undef V8_LAUNCH
    #undef V5A_LAUNCH
    CheckLaunch();
  }
  static void CheckLaunch() {
    const auto status = musaGetLastError();
    assert(status == musaSuccess && "MambaSelectiveScan MUSA launch failed");
    (void)status;
  }
};

template <>
class Operator<MambaSelectiveScan, Device::Type::kMoore>
    : public CudaMambaSelectiveScan<MambaScanMooreBackend, true, true, true> {
 public:
  using CudaMambaSelectiveScan<MambaScanMooreBackend,
                               true, true, true>::CudaMambaSelectiveScan;
};

}  // namespace infini::ops

#endif