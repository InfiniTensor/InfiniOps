#ifndef INFINI_OPS_CUDA_CHUNK_GATED_DELTA_RULE_KERNEL_H_
#define INFINI_OPS_CUDA_CHUNK_GATED_DELTA_RULE_KERNEL_H_

#include <climits>
#include <stdexcept>
#include <type_traits>

#include "base/chunk_gated_delta_rule.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/ops/chunk_gated_delta_rule/chunk_gated_delta_rule_legacy_kernel.cuh"

// cuda_fp16.h / cuda_bf16.h come from the CUDA runtime on NVIDIA and from
// the MACA cu-bridge on MetaX, where __nv_bfloat16 aliases __maca_bfloat16.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace infini::ops {
namespace chunk_gated_delta_rule_detail {
struct Layout {
  // Rows follow Views: q, k, v, g, beta, initial_state, cu_seqlens,
  // initial_state_indices, final_state_indices, out, final_state (0..10).
  // Each row stores that tensor axis strides, up to the four state axes.
  ptrdiff_t s[11][4]{};
  bool cu_i64, initial_i64, final_i64, norm, indexed, packed;
  size_t T, pool, Hk, ratio;
};

#if defined(__CUDACC__) && !defined(__MACACC__)
__device__ inline float warp_sum(float x) {
#pragma unroll
  for (int d = 8; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
  return x;
}

// A half warp owns one value channel and its 128-element recurrent state.
// Keep the state in FP32 registers for the entire packed sequence.
static __global__ void packed_bf16_128(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const float* g, const float* beta, __nv_bfloat16* state, const void* cu,
    const void* initial, const void* final, __nv_bfloat16* out, Layout p) {
  const int row = blockIdx.x, h = blockIdx.y, kh = h / p.ratio;
  const int lane = threadIdx.x % 16;
  const int dv = (blockIdx.z * blockDim.x + threadIdx.x) / 16;
  const auto begin = loadOptionalIndex(cu, p.cu_i64, row, 0);
  const auto end = loadOptionalIndex(cu, p.cu_i64, row + 1, 0);
  const auto src = loadOptionalIndex(initial, p.initial_i64, row, row);
  const auto dst = loadOptionalIndex(final, p.final_i64, row, row);
  if (begin < 0 || end < begin || end > p.T || src < 0 || src >= p.pool ||
      dst < 0 || dst >= p.pool)
    return;
  const auto base = h * p.s[5][1] + dv * p.s[5][2];
  float mem[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    mem[j] = __bfloat162float(
        state[src * p.s[5][0] + base + (lane * 8 + j) * p.s[5][3]]);
#pragma unroll 2
  for (auto t = begin; t < end; ++t) {
    float query[8], key[8], qnorm = 0, knorm = 0;
    const float decay = expf(g[t * p.s[3][1] + h * p.s[3][2]]);
    const float rate = beta[t * p.s[4][1] + h * p.s[4][2]];
    const float value = __bfloat162float(v[t * p.s[2][1] + h * p.s[2][2] + dv]);
    using V = uint4;
    constexpr int N = sizeof(V) / 2;
#pragma unroll
    for (int z = 0; z < 8; z += N) {
      auto qq = *reinterpret_cast<const V*>(q + t * p.s[0][1] + kh * p.s[0][2] +
                                            lane * N + z * 16);
      auto kk = *reinterpret_cast<const V*>(k + t * p.s[1][1] + kh * p.s[1][2] +
                                            lane * N + z * 16);
#pragma unroll
      for (int l = 0; l < N; l++) {
        float x = __bfloat162float(reinterpret_cast<__nv_bfloat16*>(&qq)[l]);
        float y = __bfloat162float(reinterpret_cast<__nv_bfloat16*>(&kk)[l]);
        query[z + l] = x;
        key[z + l] = y;
        qnorm += x * x;
        knorm += y * y;
      }
    }
    const float qs = rsqrtf(warp_sum(qnorm) + 1e-6f) * rsqrtf(128.f);
    const float ks = rsqrtf(warp_sum(knorm) + 1e-6f);
    float projection = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      key[j] *= ks;
      projection += key[j] * mem[j];
    }
    const float delta = rate * (value - decay * warp_sum(projection));
    float result = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      mem[j] = decay * mem[j] + key[j] * delta;
      result += (query[j] * qs) * mem[j];
    }
    result = warp_sum(result);
    if (lane == 0)
      out[t * p.s[9][1] + h * p.s[9][2] + dv] = __float2bfloat16(result);
  }
#pragma unroll
  for (int j = 0; j < 8; ++j)
    state[dst * p.s[5][0] + base + (lane * 8 + j) * p.s[5][3]] =
        __float2bfloat16(mem[j]);
}

#endif

template <typename Data, typename Gate, size_t D>
__global__ void kernel(float* workspace, const Data* q, const Data* k,
                       const Data* v, const Gate* g, const Gate* beta,
                       Data* state, const void* cu, const void* initial_indices,
                       const void* final_indices, Data* out, Data* final_state,
                       Layout p) {
  // q/k/v/out have a contiguous last axis, so only their first three strides
  // are passed. Initial/final state uses all axes of [pool,Hv,Dv,Dk].
  chunkGatedDeltaRuleRecurrentKernel<Data, Gate, float, D, D, D>(
      workspace, out, state, final_state, q, k, v, g, beta, cu, initial_indices,
      final_indices, p.cu_i64, p.initial_i64, p.final_i64, p.norm, p.packed,
      p.indexed, p.T, p.pool, p.Hk, p.ratio, p.s[9][0], p.s[9][1], p.s[9][2],
      p.s[5][0], p.s[5][1], p.s[5][2], p.s[5][3], p.s[10][0], p.s[10][1],
      p.s[10][2], p.s[10][3], p.s[0][0], p.s[0][1], p.s[0][2], p.s[1][0],
      p.s[1][1], p.s[1][2], p.s[2][0], p.s[2][1], p.s[2][2], p.s[3][0],
      p.s[3][1], p.s[3][2], p.s[4][0], p.s[4][1], p.s[4][2]);
}
}  // namespace chunk_gated_delta_rule_detail

// Chunked prefill kernel for gated delta rule, shared by the CUDA-like
// backends. The `Backend` type must expose `kDeviceType` and `Stream`
// (the metax and nvidia runtimes both do). Backend-specific host-side
// checks stay in the per-device providers.
template <typename Backend>
class CudaChunkGatedDeltaRule : public ChunkGatedDeltaRule {
 public:
  CudaChunkGatedDeltaRule(const Tensor q, const Tensor k, const Tensor v,
                          const Tensor g, const Tensor beta,
                          Tensor initial_state,
                          const std::optional<Tensor> cu_seqlens,
                          const std::optional<Tensor> initial_state_indices,
                          const std::optional<Tensor> final_state_indices,
                          Tensor out, std::optional<Tensor> final_state,
                          bool use_qk_l2norm, size_t chunk_size)
      : ChunkGatedDeltaRule(q, k, v, g, beta, initial_state, cu_seqlens,
                            initial_state_indices, final_state_indices, out,
                            final_state, use_qk_l2norm, chunk_size) {
    if (v.shape()[3] != D_ || (D_ != 64 && D_ != 128))
      throw std::invalid_argument("chunk delta kernels require Dk=Dv64/128");
    if (B_ >= static_cast<size_t>(INT_MAX) || Hv_ > 65535 ||
        Hk_ > static_cast<size_t>(INT_MAX))
      throw std::invalid_argument("chunk delta launch extent unsupported");
    const auto maximum = std::numeric_limits<size_t>::max();
    const size_t per_head = D_ * D_ * sizeof(float);
    if (B_ > maximum / Hv_ || B_ * Hv_ > maximum / per_head)
      throw std::overflow_error("chunk delta workspace size overflows");
    bytes_ = B_ * Hv_ * per_head;
    if (bytes_ / sizeof(float) >
        static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()))
      throw std::overflow_error(
          "chunk delta workspace element offset exceeds ptrdiff");
    p_.pool = pool_;
    p_.Hk = Hk_;
    p_.ratio = Hv_ / Hk_;
    p_.norm = norm_;
    p_.T = T_;
    p_.packed = metadata_[6].has_value();
    p_.indexed = metadata_[7].has_value() || metadata_[8].has_value();
    p_.cu_i64 = metadata_[6] && metadata_[6]->dtype() == DataType::kInt64;
    p_.initial_i64 = metadata_[7] && metadata_[7]->dtype() == DataType::kInt64;
    p_.final_i64 = metadata_[8] && metadata_[8]->dtype() == DataType::kInt64;
    // The kernel reads the last data axis with an implicit stride of 1 and
    // consumes only the first three strides of each 4-D tensor, so the
    // innermost axis must be contiguous. This also rejects channels-last
    // tensors (torch 4-D copies can be channels-last by default), which
    // would otherwise be read misaligned and silently produce wrong
    // results; the base-class check for this is a debug-only assert.
    for (const auto i : {size_t{0}, size_t{1}, size_t{2}, size_t{9}}) {
      if (metadata_[i] && metadata_[i]->numel() &&
          metadata_[i]->strides()[3] != 1)
        throw std::invalid_argument(
            "chunk delta innermost data dimension must be contiguous");
    }
    for (size_t i = 0; i < metadata_.size(); ++i)
      if (metadata_[i])
        for (size_t j = 0; j < metadata_[i]->strides().size(); ++j)
          p_.s[i][j] = metadata_[i]->strides()[j];
  }

  size_t workspace_size_in_bytes() const override { return bytes_; }

  // The dispatch Call path passes an explicit workspace when the caller
  // provides one (C API / engine). Callers without workspace acquisition
  // (python bindings) fall back to a buffer owned by this instance.
  // `Operator::operator()` resets `workspace_` from the handle on every
  // call, so the fallback allocation is cached and reused across
  // invocations (CudaDeviceBuffer::Allocate is idempotent for equal or
  // smaller sizes).
  void UseWorkspace() const {
    if (workspace_ && workspace_size_in_bytes_ >= bytes_) return;
    auto* self = const_cast<CudaChunkGatedDeltaRule*>(this);
    self->workspace_ = self->scratch_.Allocate(bytes_);
    self->workspace_size_in_bytes_ = bytes_;
  }

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor g, const Tensor beta, Tensor initial_state,
                  const std::optional<Tensor> cu_seqlens,
                  const std::optional<Tensor> initial_state_indices,
                  const std::optional<Tensor> final_state_indices, Tensor out,
                  std::optional<Tensor> final_state, bool use_qk_l2norm,
                  size_t chunk_size) const override {
    const Views views{q,
                      k,
                      v,
                      g,
                      beta,
                      initial_state,
                      cu_seqlens,
                      initial_state_indices,
                      final_state_indices,
                      out,
                      final_state};
    CheckInvocation(views, use_qk_l2norm, chunk_size);
    if (!B_) return;
    UseWorkspace();
    switch (data_type_) {
      case DataType::kFloat16:
        gate<half>(views);
        break;
      case DataType::kBFloat16:
        gate<__nv_bfloat16>(views);
        break;
      case DataType::kFloat32:
        gate<float>(views);
        break;
      default:
        throw std::invalid_argument("chunk delta data dtype unsupported");
    }
  }

 protected:
  ~CudaChunkGatedDeltaRule() = default;

 private:
  size_t bytes_{0};
  chunk_gated_delta_rule_detail::Layout p_{};
  // Fallback scratch for dispatch paths that provide no workspace. The
  // device memory outlives every asynchronous launch of this instance.
  mutable CudaDeviceBuffer<Runtime<Backend::kDeviceType>> scratch_;

 protected:
  template <typename Data>
  void gate(const Views& v) const {
    switch (gate_type_) {
      case DataType::kFloat16:
        dimension<Data, half>(v);
        break;
      case DataType::kBFloat16:
        dimension<Data, __nv_bfloat16>(v);
        break;
      case DataType::kFloat32:
        dimension<Data, float>(v);
        break;
      default:
        throw std::invalid_argument("chunk delta gate dtype unsupported");
    }
  }

  template <typename Data, typename Gate>
  void dimension(const Views& v) const {
    if (D_ == 64)
      launch<Data, Gate, 64>(v);
    else
      launch<Data, Gate, 128>(v);
  }

  template <typename Data, typename Gate, size_t D>
  void launch(const Views& v) const {
    auto ptr = [&](size_t i) -> void* {
      return v[i] ? const_cast<void*>(v[i]->data()) : nullptr;
    };
    dim3 grid(static_cast<unsigned int>(B_), static_cast<unsigned int>(Hv_), 1);
    const auto stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : nullptr);
#if defined(__CUDACC__) && !defined(__MACACC__)
    if constexpr (D == 128 && std::is_same_v<Data, __nv_bfloat16> &&
                  std::is_same_v<Gate, float>) {
      // Each lane reads eight adjacent BF16 elements of Q and K.
      const auto aligned = [&](int idx) {
        return (reinterpret_cast<uintptr_t>(ptr(idx)) % 16 == 0) &&
               p_.s[idx][1] % 8 == 0 && p_.s[idx][2] % 8 == 0;
      };
      if (p_.packed && p_.norm && ptr(7) && ptr(8) && aligned(0) &&
          aligned(1)) {
        grid.z = 8;
        chunk_gated_delta_rule_detail::
            packed_bf16_128<<<grid, 256, 0, stream>>>(
                static_cast<const Data*>(ptr(0)),
                static_cast<const Data*>(ptr(1)),
                static_cast<const Data*>(ptr(2)),
                static_cast<const Gate*>(ptr(3)),
                static_cast<const Gate*>(ptr(4)), static_cast<Data*>(ptr(5)),
                ptr(6), ptr(7), ptr(8), static_cast<Data*>(ptr(9)), p_);
        return;
      }
    }
#endif
    chunk_gated_delta_rule_detail::kernel<Data, Gate, D>
        <<<grid, D, 0, stream>>>(
            static_cast<float*>(workspace_), static_cast<const Data*>(ptr(0)),
            static_cast<const Data*>(ptr(1)), static_cast<const Data*>(ptr(2)),
            static_cast<const Gate*>(ptr(3)), static_cast<const Gate*>(ptr(4)),
            static_cast<Data*>(ptr(5)), ptr(6), ptr(7), ptr(8),
            static_cast<Data*>(ptr(9)), static_cast<Data*>(ptr(10)), p_);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_CUDA_CHUNK_GATED_DELTA_RULE_KERNEL_H_
