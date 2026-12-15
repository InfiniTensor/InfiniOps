// Adapted from InfiniCore 1ab85ef1d3c2bce49edf1fc73a5b48becaf7552e:
// src/infiniop/ops/mamba_selective_scan/nvidia/mamba_selective_scan_nvidia.cu.
// Modified for InfiniOps: layout, type dispatch and runtime integration.
// Copyright 2025 InfiniTensor; MIT notice: LICENSES/InfiniCore-MIT.txt.
#ifndef INFINI_OPS_CUDA_MAMBA_SELECTIVE_SCAN_KERNEL_H_
#define INFINI_OPS_CUDA_MAMBA_SELECTIVE_SCAN_KERNEL_H_
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <type_traits>

#include "base/mamba_selective_scan.h"
#include "caster.h"
#include "dispatcher.h"

namespace infini::ops {
namespace mamba_scan_detail {
template <bool Contiguous>
__device__ __forceinline__ std::size_t Offset(const MambaScanLayout& p, int i,
                                              std::size_t batch, std::size_t t,
                                              std::size_t ch) {
  if constexpr (Contiguous) {
    if (i == 5) return batch * p.states + t;
    if (i == 6 || i == 8) return batch;
    if (i == 9) return (batch * p.channels + t) * p.states + ch;
    return (batch * p.length + t) *
               ((i == 3 || i == 4) ? p.states : p.channels) +
           ch;
  }
  return batch * p.strides[i][0] + t * p.strides[i][1] + ch * p.strides[i][2];
}
template <Device::Type Dev, typename T, typename P, bool Contiguous,
          bool CacheALog>
__global__ void Scan(T* out, const T* x, const T* dt, const T* b, const T* c,
                     const P* a_log, const P* d, const T* gate, const T* bias,
                     float* state, MambaScanLayout p, std::size_t first) {
  const std::size_t linear =
      first + static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear >= p.batch * p.channels) return;
  const auto ch = linear % p.channels, batch = linear / p.channels;

  // Mamba-1.4B uses 16 SSM states. On the enabled backend, A_log is invariant
  // over time, so cache its transformed values across a multi-token prefill.
  // Keep the original loop for decode and all other state sizes.
  if constexpr (CacheALog) {
    if (p.states == 16 && p.length > 1) {
      float a_cache[16];
      for (std::size_t n = 0; n < 16; ++n) {
        a_cache[n] = -expf(Caster<Dev>::template Cast<float>(
            a_log[Offset<Contiguous>(p, 5, ch, n, 0)]));
      }
      for (std::size_t t = 0; t < p.length; ++t) {
        const float xt = Caster<Dev>::template Cast<float>(
            x[Offset<Contiguous>(p, 1, batch, t, ch)]);
        const float z = Caster<Dev>::template Cast<float>(
                            dt[Offset<Contiguous>(p, 2, batch, t, ch)]) +
                        Caster<Dev>::template Cast<float>(
                            bias[Offset<Contiguous>(p, 8, ch, 0, 0)]);
        const float dtv = z > 20.0f ? z : log1pf(expf(z));
        float y = 0.0f;
        for (std::size_t n = 0; n < 16; ++n) {
          const float discrete_a = expf(a_cache[n] * dtv);
          const float bn = Caster<Dev>::template Cast<float>(
              b[Offset<Contiguous>(p, 3, batch, t, n)]);
          const float cn = Caster<Dev>::template Cast<float>(
              c[Offset<Contiguous>(p, 4, batch, t, n)]);
          const auto si = Offset<Contiguous>(p, 9, batch, ch, n);
          const float s = discrete_a * state[si] + dtv * bn * xt;
          state[si] = s;
          y += s * cn;
        }
        y += xt * Caster<Dev>::template Cast<float>(
                      d[Offset<Contiguous>(p, 6, ch, 0, 0)]);
        const float g = Caster<Dev>::template Cast<float>(
            gate[Offset<Contiguous>(p, 7, batch, t, ch)]);
        y *= g / (1.0f + expf(-g));
        out[Offset<Contiguous>(p, 0, batch, t, ch)] =
            Caster<Dev>::template Cast<T>(y);
      }
      return;
    }
  }

  for (std::size_t t = 0; t < p.length; ++t) {
    const float xt = Caster<Dev>::template Cast<float>(
        x[Offset<Contiguous>(p, 1, batch, t, ch)]);
    const float z = Caster<Dev>::template Cast<float>(
                        dt[Offset<Contiguous>(p, 2, batch, t, ch)]) +
                    Caster<Dev>::template Cast<float>(
                        bias[Offset<Contiguous>(p, 8, ch, 0, 0)]);
    const float dtv = z > 20.0f ? z : log1pf(expf(z));
    float y = 0.0f;
    for (std::size_t n = 0; n < p.states; ++n) {
      const float a = -expf(Caster<Dev>::template Cast<float>(
          a_log[Offset<Contiguous>(p, 5, ch, n, 0)]));
      const float discrete_a = expf(a * dtv);
      const float bn = Caster<Dev>::template Cast<float>(
          b[Offset<Contiguous>(p, 3, batch, t, n)]);
      const float cn = Caster<Dev>::template Cast<float>(
          c[Offset<Contiguous>(p, 4, batch, t, n)]);
      const auto si = Offset<Contiguous>(p, 9, batch, ch, n);
      const float s = discrete_a * state[si] + dtv * bn * xt;
      state[si] = s;
      y += s * cn;
    }
    y += xt * Caster<Dev>::template Cast<float>(
                  d[Offset<Contiguous>(p, 6, ch, 0, 0)]);
    const float g = Caster<Dev>::template Cast<float>(
        gate[Offset<Contiguous>(p, 7, batch, t, ch)]);
    y *= g / (1.0f + expf(-g));
    out[Offset<Contiguous>(p, 0, batch, t, ch)] =
        Caster<Dev>::template Cast<T>(y);
  }
}

// Existing V9 Decode16 path: each half-warp updates one channel's 16 states.
// `PrecomputedA` selects the V9 input convention (already-negative A).
template <Device::Type Dev, typename T, typename P, bool PrecomputedA>
__global__ void Decode16(T* out, const T* x, const T* dt, const T* b,
                         const T* c, const P* a_or_a_log, const P* d,
                         const T* gate, const T* bias, float* state,
                         std::size_t channels) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned state_index = lane & 15u;
  const std::size_t linear = static_cast<std::size_t>(blockIdx.x) * 16u +
                             static_cast<std::size_t>(threadIdx.x / 16u);
  const std::size_t batch = linear / channels;
  const std::size_t channel = linear % channels;
  const std::size_t x_index = linear;
  const float xt = Caster<Dev>::template Cast<float>(x[x_index]);
  const float delta_raw = Caster<Dev>::template Cast<float>(dt[x_index]) +
                          Caster<Dev>::template Cast<float>(bias[channel]);
  const float delta = delta_raw > 20.0f
                          ? delta_raw
                          : log1pf(expf(delta_raw));
  const std::size_t state_index_flat = linear * 16u + state_index;
  const float a_value = Caster<Dev>::template Cast<float>(
      a_or_a_log[channel * 16u + state_index]);
  const float a = PrecomputedA ? a_value : -expf(a_value);
  const float discrete_a = expf(a * delta);
  const float bn = Caster<Dev>::template Cast<float>(
      b[batch * 16u + state_index]);
  const float cn = Caster<Dev>::template Cast<float>(
      c[batch * 16u + state_index]);
  const float updated = discrete_a * state[state_index_flat] +
                        delta * bn * xt;
  state[state_index_flat] = updated;

  float partial = updated * cn;
  for (unsigned offset = 8; offset; offset >>= 1)
    partial += __shfl_down_sync(0xffffffffu, partial, offset, 16);

  if (state_index == 0) {
    const float d_value = Caster<Dev>::template Cast<float>(d[channel]);
    const float gate_value = Caster<Dev>::template Cast<float>(gate[x_index]);
    const float y = (partial + xt * d_value) *
                    (gate_value / (1.0f + expf(-gate_value)));
    out[x_index] = Caster<Dev>::template Cast<T>(y);
  }
}
}  // namespace mamba_scan_detail

template <typename Backend, bool CacheALog = false, bool WarpTimeScan = false,
          bool WarpDecode16 = false>
class CudaMambaSelectiveScan : public MambaSelectiveScan {
 public:
  static bool supports(Tensor out, const Tensor x, const Tensor dt,
                       const Tensor b, const Tensor c, const Tensor a_log,
                       const Tensor d, const Tensor gate, const Tensor dt_bias,
                       Tensor state) {
    try {
      ValidateMetadata({out, x, dt, b, c, a_log, d, gate, dt_bias, state});
      return a_log.dtype() == x.dtype() ||
             Backend::kDeviceType == Device::Type::kNvidia;
    } catch (const std::invalid_argument&) {
      return false;
    } catch (const std::overflow_error&) {
      return false;
    }
  }
  CudaMambaSelectiveScan(Tensor out, const Tensor x, const Tensor dt,
                         const Tensor b, const Tensor c, const Tensor a_log,
                         const Tensor d, const Tensor gate,
                         const Tensor dt_bias, Tensor state)
      : MambaSelectiveScan(out, x, dt, b, c, a_log, d, gate, dt_bias, state),
        prepared_metadata_{out, x, dt, b, c, a_log, d, gate, dt_bias, state} {
    if (a_log.dtype() != x.dtype() &&
        Backend::kDeviceType != Device::Type::kNvidia)
      throw std::invalid_argument(
          "CUDA MambaSelectiveScan backend does not support mixed F32 "
          "parameters");
  }
  void operator()(Tensor out, const Tensor x, const Tensor dt, const Tensor b,
                  const Tensor c, const Tensor a_log, const Tensor d,
                  const Tensor gate, const Tensor dt_bias,
                  Tensor state) const override {
    const std::array<Tensor, 10> tensors{out,   x, dt,   b,       c,
                                         a_log, d, gate, dt_bias, state};
    for (size_t i = 0; i < tensors.size(); ++i) {
      const auto& t = tensors[i];
      const auto& cached = prepared_metadata_[i];
      if (t.shape() != cached.shape() || t.strides() != cached.strides() ||
          t.dtype() != cached.dtype() || t.device() != cached.device() ||
          (t.numel() && !t.data()))
        throw std::invalid_argument(
            "MambaSelectiveScan metadata changed or nonempty storage is null");
    }
    if (!layout_.batch || !layout_.length || !layout_.channels) return;
    if constexpr (WarpTimeScan) {
      if (dtype_ == DataType::kFloat32 && layout_.batch == 1 &&
          layout_.states == 16 && layout_.length > 1 &&
          layout_.channels <= 65535 &&
          layout_.strides[0][1] == 1 &&
          layout_.strides[0][2] == static_cast<std::ptrdiff_t>(layout_.length) &&
          layout_.strides[1][1] == 1 &&
          layout_.strides[1][2] == static_cast<std::ptrdiff_t>(layout_.length) &&
          layout_.strides[2][1] == 1 &&
          layout_.strides[2][2] == static_cast<std::ptrdiff_t>(layout_.length) &&
          layout_.strides[3][1] == 1 &&
          layout_.strides[3][2] == static_cast<std::ptrdiff_t>(layout_.length) &&
          layout_.strides[4][1] == 1 &&
          layout_.strides[4][2] == static_cast<std::ptrdiff_t>(layout_.length) &&
          layout_.strides[5][1] == 1 && layout_.strides[6][0] == 1 &&
          layout_.strides[7][1] == 1 &&
          layout_.strides[7][2] == static_cast<std::ptrdiff_t>(layout_.length) && layout_.strides[8][0] == 1 &&
          layout_.strides[9][1] == 16 && layout_.strides[9][2] == 1) {
        Backend::LaunchWarpScan(out, x, dt, b, c, a_log, d, gate, dt_bias,
                                state, layout_, stream_);
        return;
      }
    }
    DispatchFunc<
        List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16>>(
        dtype_,
        [&](auto tag) {
          using T = TypeMapType<Backend::kDeviceType, decltype(tag)::value>;
          auto launch = [&](auto* parameter_type) {
            using P = std::remove_pointer_t<decltype(parameter_type)>;
            const auto stream = static_cast<typename Backend::Stream>(stream_);
            if constexpr (WarpDecode16) {
              if (layout_.contiguous && layout_.length == 1 &&
                  layout_.states == 16 && layout_.channels % 16 == 0) {
                const auto count = layout_.batch * layout_.channels;
                const dim3 blocks(static_cast<unsigned>((count + 15) / 16));
                const char* direct_a =
                    std::getenv("INFINIOPS_PHASE7_PRECOMPUTED_A");
                const bool use_precomputed_a = direct_a != nullptr &&
                    direct_a[0] == '1' && direct_a[1] == '\0';
                if (use_precomputed_a) {
                  mamba_scan_detail::Decode16<Backend::kDeviceType, T, P, true>
                      <<<blocks, 256, 0, stream>>>(
                          static_cast<T*>(out.data()),
                          static_cast<const T*>(x.data()),
                          static_cast<const T*>(dt.data()),
                          static_cast<const T*>(b.data()),
                          static_cast<const T*>(c.data()),
                          static_cast<const P*>(a_log.data()),
                          static_cast<const P*>(d.data()),
                          static_cast<const T*>(gate.data()),
                          static_cast<const T*>(dt_bias.data()),
                          static_cast<float*>(state.data()), layout_.channels);
                } else {
                  mamba_scan_detail::Decode16<Backend::kDeviceType, T, P, false>
                      <<<blocks, 256, 0, stream>>>(
                          static_cast<T*>(out.data()),
                          static_cast<const T*>(x.data()),
                          static_cast<const T*>(dt.data()),
                          static_cast<const T*>(b.data()),
                          static_cast<const T*>(c.data()),
                          static_cast<const P*>(a_log.data()),
                          static_cast<const P*>(d.data()),
                          static_cast<const T*>(gate.data()),
                          static_cast<const T*>(dt_bias.data()),
                          static_cast<float*>(state.data()), layout_.channels);
                }
                Backend::CheckLaunch();
                return;
              }
            }
            constexpr std::size_t cap = 65535u * 256u;
            const auto total = layout_.batch * layout_.channels;
            for (std::size_t first = 0; first < total;) {
              const auto count = std::min(cap, total - first);
              const dim3 blocks(static_cast<unsigned>((count + 255) / 256));
              if (layout_.contiguous)
                mamba_scan_detail::Scan<Backend::kDeviceType, T, P, true,
                                        CacheALog>
                    <<<blocks, 256, 0, stream>>>(
                        static_cast<T*>(out.data()),
                        static_cast<const T*>(x.data()),
                        static_cast<const T*>(dt.data()),
                        static_cast<const T*>(b.data()),
                        static_cast<const T*>(c.data()),
                        static_cast<const P*>(a_log.data()),
                        static_cast<const P*>(d.data()),
                        static_cast<const T*>(gate.data()),
                        static_cast<const T*>(dt_bias.data()),
                        static_cast<float*>(state.data()), layout_, first);
              else
                mamba_scan_detail::Scan<Backend::kDeviceType, T, P, false,
                                        CacheALog>
                    <<<blocks, 256, 0, stream>>>(
                        static_cast<T*>(out.data()),
                        static_cast<const T*>(x.data()),
                        static_cast<const T*>(dt.data()),
                        static_cast<const T*>(b.data()),
                        static_cast<const T*>(c.data()),
                        static_cast<const P*>(a_log.data()),
                        static_cast<const P*>(d.data()),
                        static_cast<const T*>(gate.data()),
                        static_cast<const T*>(dt_bias.data()),
                        static_cast<float*>(state.data()), layout_, first);
              Backend::CheckLaunch();
              first += count;
            }
          };
          if (a_log.dtype() == DataType::kFloat32)
            launch(static_cast<float*>(nullptr));
          else
            launch(static_cast<T*>(nullptr));
        },
        "CudaMambaSelectiveScan");
  }

 private:
  // TensorView owns metadata only; snapshots do not retain tensor allocations.
  std::array<Tensor, 10> prepared_metadata_;
};
}  // namespace infini::ops
#endif