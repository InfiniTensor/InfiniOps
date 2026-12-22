#include <musa_runtime.h>

#include <cstddef>
#include <cstdint>

#include "native/cuda/moore/ops/mamba_selective_scan/kernel.h"
#include "native/cuda/moore/ops/mamba_selective_scan_precomputed_a/kernel.h"

namespace infini::ops::mamba_warp_detail {
template <int Items>
__global__ void Metric5V8PrecomputedA(float* out, const float* x,
                                      const float* dt, const float* b,
                                      const float* c, const float* a_negative,
                                      const float* d, const float* gate,
                                      const float* bias, float* state,
                                      MambaScanLayout p) {
  constexpr unsigned Mask = 0xffffffffu;
  constexpr int Tile = 32 * Items;
  const int lane = threadIdx.x & 31;
  const int warp = (threadIdx.x >> 5) & 1;
  const int channel_in_cta = threadIdx.x >> 6;
  const std::size_t ch =
      static_cast<std::size_t>(blockIdx.x) * 2 + channel_in_cta;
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
        const float z =
            dt[t * p.strides[2][1] + ch * p.strides[2][2]] + bias[ch];
        delta[i] = z > 20.0f ? z : log1pf(expf(z));
      }
    }
    for (int n = warp * 8; n < warp * 8 + 8; ++n) {
      float a = 0.0f, initial = 0.0f;
      if (lane == 0) {
        a = a_negative[ch * 16 + n];
        initial = state[ch * 16 + n];
      }
      a = __shfl_sync(Mask, a, 0, 32);
      initial = __shfl_sync(Mask, initial, 0, 32);
      float av[Items], bv[Items];
      float b_items[Items];
      if constexpr (Items == 4) {
        if (vector_bc && base + lane * Items + Items <= p.length) {
          const auto b_offset =
              (base + lane * Items) * p.strides[3][1] + n * p.strides[3][2];
          const float4 b4 = *reinterpret_cast<const float4*>(b + b_offset);
          b_items[0] = b4.x;
          b_items[1] = b4.y;
          b_items[2] = b4.z;
          b_items[3] = b4.w;
        } else {
#pragma unroll
          for (int i = 0; i < Items; ++i) {
            const auto t = base + lane * Items + i;
            b_items[i] = t < p.length
                             ? b[t * p.strides[3][1] + n * p.strides[3][2]]
                             : 0.0f;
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
            bv[i] =
                delta[i] * b[t * p.strides[3][1] + n * p.strides[3][2]] * xv[i];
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
          const auto c_offset =
              (base + lane * Items) * p.strides[4][1] + n * p.strides[4][2];
          const float4 c4 = *reinterpret_cast<const float4*>(c + c_offset);
          c_items[0] = c4.x;
          c_items[1] = c4.y;
          c_items[2] = c4.z;
          c_items[3] = c4.w;
        } else {
#pragma unroll
          for (int i = 0; i < Items; ++i) {
            const auto t = base + lane * Items + i;
            c_items[i] = t < p.length
                             ? c[t * p.strides[4][1] + n * p.strides[4][2]]
                             : 0.0f;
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
    for (int i = 0; i < Items; ++i)
      partial_y[channel_in_cta][warp][i][lane] = y[i];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int i = 0; i < Items; ++i) {
        const auto t = base + lane * Items + i;
        if (t < p.length) {
          const float projected = partial_y[channel_in_cta][0][i][lane] +
                                  partial_y[channel_in_cta][1][i][lane] +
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
}  // namespace infini::ops::mamba_warp_detail
template <bool Hybrid>
__device__ __forceinline__ float metric5_grid_exp(float x) {
  return expf(x);
}
namespace infini::ops::mamba_scan_detail {
template <Device::Type Dev, typename T, typename P, bool Transposed,
          bool Hybrid>
__global__ void Metric5DecodeGrid(
    T* __restrict__ out, const T* __restrict__ x, const T* __restrict__ dt,
    const T* __restrict__ b, const T* __restrict__ c,
    const P* __restrict__ a_negative, const P* __restrict__ d,
    const T* __restrict__ gate, const T* __restrict__ bias,
    float* __restrict__ state, std::size_t, std::size_t total_channels) {
  constexpr unsigned channels = 4096;
  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5u;
  const unsigned state_group = lane & 3u;
  const unsigned batch = Transposed ? blockIdx.x : blockIdx.y;
  const unsigned block = Transposed ? blockIdx.y : blockIdx.x;
  const unsigned channel = block * (blockDim.x / 4) + warp * 8 + (lane >> 2);
  if (channel >= channels) return;
  const unsigned linear = batch * channels + channel;
  float xt = 0.0f;
  float delta = 0.0f;
  if (state_group == 0) {
    xt = Caster<Dev>::template Cast<float>(x[linear]);
    const float delta_raw = Caster<Dev>::template Cast<float>(dt[linear]) +
                            Caster<Dev>::template Cast<float>(bias[channel]);
    // Keep the reference Softplus formula; only remove redundant per-State-lane
    // work.
    delta = log1pf(expf(delta_raw));
  }
  // One lane computes channel-shared scalars; other State lanes reuse them.
  delta = __shfl_sync(0xffffffffu, delta, 0, 4);
  xt = __shfl_sync(0xffffffffu, xt, 0, 4);
  const unsigned state_base = state_group * 4u;
  const unsigned state_flat_base = linear * 16u + state_base;
  float partial = 0.0f;
  if constexpr (std::is_same_v<T, float> && std::is_same_v<P, float>) {
    // The supported FP32 T2 layout makes all four vectors 16-byte aligned:
    // N=16 and each lane owns one contiguous four-state segment.
    const auto* a_ptr = reinterpret_cast<const float4*>(
        a_negative + channel * 16u + state_base);
    const auto* b_ptr =
        reinterpret_cast<const float4*>(b + batch * 16u + state_base);
    const auto* c_ptr =
        reinterpret_cast<const float4*>(c + batch * 16u + state_base);
    auto* s_ptr = reinterpret_cast<float4*>(state + state_flat_base);
    const float4 av = *a_ptr;
    const float4 bv = *b_ptr;
    const float4 cv = *c_ptr;
    const float4 sv = *s_ptr;
    float4 uv;
    uv.x = metric5_grid_exp<Hybrid>(av.x * delta) * sv.x + (delta * bv.x) * xt;
    uv.y = metric5_grid_exp<Hybrid>(av.y * delta) * sv.y + (delta * bv.y) * xt;
    uv.z = metric5_grid_exp<Hybrid>(av.z * delta) * sv.z + (delta * bv.z) * xt;
    uv.w = metric5_grid_exp<Hybrid>(av.w * delta) * sv.w + (delta * bv.w) * xt;
    *s_ptr = uv;
    partial = (uv.x * cv.x + uv.y * cv.y) + (uv.z * cv.z + uv.w * cv.w);
  } else {
#pragma unroll
    for (unsigned item = 0; item < 4; ++item) {
      const unsigned state_index = state_base + item;
      const float a = Caster<Dev>::template Cast<float>(
          a_negative[channel * 16u + state_index]);
      const float discrete_a = expf(a * delta);
      const float bn =
          Caster<Dev>::template Cast<float>(b[batch * 16u + state_index]);
      const float cn =
          Caster<Dev>::template Cast<float>(c[batch * 16u + state_index]);
      const std::size_t state_index_flat = state_flat_base + item;
      const float updated =
          discrete_a * state[state_index_flat] + delta * bn * xt;
      state[state_index_flat] = updated;
      partial += updated * cn;
    }
  }
  partial += __shfl_down_sync(0xffffffffu, partial, 2, 4);
  partial += __shfl_down_sync(0xffffffffu, partial, 1, 4);
  if (state_group == 0) {
    const float d_value = Caster<Dev>::template Cast<float>(d[channel]);
    const float gate_value = Caster<Dev>::template Cast<float>(gate[linear]);
    const float y = (partial + xt * d_value) *
                    (gate_value * __frcp_rn(1.0f + __expf(-gate_value)));
    out[linear] = Caster<Dev>::template Cast<T>(y);
  }
}
}  // namespace infini::ops::mamba_scan_detail

namespace infini::ops {
namespace {
using Operands = std::array<Tensor, 10>;

bool Overlaps(const Tensor a, const Tensor b) {
  const auto first = reinterpret_cast<std::uintptr_t>(a.data());
  const auto second = reinterpret_cast<std::uintptr_t>(b.data());
  return first <= second ? second - first < a.numel() * sizeof(float)
                         : first - second < b.numel() * sizeof(float);
}

bool Eligible(const Operands& args) {
  const auto x = args[1];
  if (x.device().type() != Device::Type::kMoore || x.ndim() != 3 ||
      x.size(0) == 0 || x.size(0) > 16 || x.size(1) == 0 || x.size(1) > 4096 ||
      x.size(2) != 4096)
    return false;
  const auto length = x.size(1);
  if (length != 1 && (x.size(0) != 1 || length % 4 != 0)) return false;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const auto tensor = args[i];
    if (tensor.device() != x.device() || tensor.dtype() != DataType::kFloat32 ||
        tensor.data() == nullptr)
      return false;
    if (length != 1 && (i == 3 || i == 4)) {
      if (tensor.ndim() != 3 ||
          tensor.shape() != Tensor::Shape{1, length, 16} ||
          tensor.strides()[1] != 1 || tensor.strides()[2] != length ||
          reinterpret_cast<std::uintptr_t>(tensor.data()) % alignof(float4) !=
              0)
        return false;
    } else if (!tensor.IsContiguous()) {
      return false;
    }
  }
  for (std::size_t i = 1; i < args.size(); ++i)
    if (Overlaps(args[0], args[i]) || (i != 9 && Overlaps(args[9], args[i])))
      return false;
  try {
    return MambaSelectiveScan::ValidateMetadata(args).states == 16;
  } catch (const std::invalid_argument&) {
    return false;
  }
}
}  // namespace

using PrecomputedScan =
    Operator<MambaSelectiveScanPrecomputedA, Device::Type::kMoore>;

bool PrecomputedScan::supports(Tensor out, const Tensor x, const Tensor dt,
                               const Tensor b, const Tensor c,
                               const Tensor a_negative, const Tensor d,
                               const Tensor gate, const Tensor dt_bias,
                               Tensor state) {
  return Eligible({out, x, dt, b, c, a_negative, d, gate, dt_bias, state});
}

void PrecomputedScan::operator()(Tensor out, const Tensor x, const Tensor dt,
                                 const Tensor b, const Tensor c,
                                 const Tensor a_negative, const Tensor d,
                                 const Tensor gate, const Tensor dt_bias,
                                 Tensor state) const {
  const Operands args{out, x, dt, b, c, a_negative, d, gate, dt_bias, state};
  if (!Eligible(args))
    throw std::invalid_argument("Unsupported precomputed Mamba scan metadata.");
  const auto layout = MambaSelectiveScan::ValidateMetadata(args);
  const auto stream = static_cast<musaStream_t>(stream_);
  const auto input = [&](std::size_t i) {
    return static_cast<const float*>(args[i].data());
  };
  auto* output = static_cast<float*>(out.data());
  auto* history = static_cast<float*>(state.data());
  if (layout.length == 1) {
    mamba_scan_detail::Metric5DecodeGrid<Device::Type::kMoore, float, float,
                                         true, false>
        <<<dim3(layout.batch, 256), 64, 0, stream>>>(
            output, input(1), input(2), input(3), input(4), input(5), input(6),
            input(7), input(8), history, layout.channels,
            layout.channels * layout.batch);
  } else {
    mamba_warp_detail::Metric5V8PrecomputedA<4>
        <<<dim3((layout.channels + 1) / 2), 128, 0, stream>>>(
            output, input(1), input(2), input(3), input(4), input(5), input(6),
            input(7), input(8), history, layout);
  }
  if (musaGetLastError() != musaSuccess)
    throw std::runtime_error("Precomputed Mamba scan launch failed.");
}
}  // namespace infini::ops
