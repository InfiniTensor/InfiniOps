#ifndef INFINI_OPS_METAX_ARGMAX_KERNEL_H_
#define INFINI_OPS_METAX_ARGMAX_KERNEL_H_

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <type_traits>

#include "base/argmax.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"

namespace infini::ops::metax_argmax_detail {

constexpr int kWaveSize = 64;
constexpr int kThreads = 256;
constexpr int kMaxBlocks = 128;

struct ValIdx {
  float val;
  int32_t idx;
};

__device__ __forceinline__ bool Better(float v, int32_t i, float bv,
                                       int32_t bi) {
  const bool vn = isnan(v);
  const bool bn = isnan(bv);
  if (vn || bn) {
    return vn && (!bn || i < bi);
  }
  return (v > bv) || (v == bv && i < bi);
}

__device__ __forceinline__ void Wave64ReduceMax(float& val, int32_t& idx) {
#pragma unroll
  for (int off = 32; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(UINT64_MAX, val, off, 64);
    const int32_t oi = __shfl_xor_sync(UINT64_MAX, idx, off, 64);
    if (Better(ov, oi, val, idx)) {
      val = ov;
      idx = oi;
    }
  }
}

__global__ void ArgmaxStage1Bf16Vec8Kernel(const uint4* __restrict__ in4,
                                           ValIdx* __restrict__ partials,
                                           int n4) {
  float bv = -INFINITY;
  int32_t bi = INT32_MAX;
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int i = tid; i < n4; i += stride) {
    const uint4 u = in4[i];
    const uint32_t words[4] = {u.x, u.y, u.z, u.w};
    const int32_t base = i * 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float v0 = __uint_as_float(words[j] << 16);
      const int32_t i0 = base + j * 2;
      if (Better(v0, i0, bv, bi)) {
        bv = v0;
        bi = i0;
      }
      const float v1 = __uint_as_float(words[j] & 0xFFFF0000u);
      const int32_t i1 = i0 + 1;
      if (Better(v1, i1, bv, bi)) {
        bv = v1;
        bi = i1;
      }
    }
  }
  Wave64ReduceMax(bv, bi);
  __shared__ float s_val[4];
  __shared__ int32_t s_idx[4];
  const int wave = static_cast<int>(threadIdx.x) >> 6;
  const int lane = static_cast<int>(threadIdx.x) & 63;
  if (lane == 0) {
    s_val[wave] = bv;
    s_idx[wave] = bi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float fv = s_val[0];
    int32_t fi = s_idx[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (Better(s_val[w], s_idx[w], fv, fi)) {
        fv = s_val[w];
        fi = s_idx[w];
      }
    }
    partials[blockIdx.x] = {fv, fi};
  }
}

template <typename T>
__global__ void ArgmaxStage1GenericKernel(const T* __restrict__ in,
                                          ValIdx* __restrict__ partials,
                                          int numel) {
  float bv = -INFINITY;
  int32_t bi = INT32_MAX;
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int i = tid; i < numel; i += stride) {
    const float v = Caster<Device::Type::kMetax>::template Cast<float>(in[i]);
    if (Better(v, i, bv, bi)) {
      bv = v;
      bi = i;
    }
  }
  Wave64ReduceMax(bv, bi);
  __shared__ float s_val[4];
  __shared__ int32_t s_idx[4];
  const int wave = static_cast<int>(threadIdx.x) >> 6;
  const int lane = static_cast<int>(threadIdx.x) & 63;
  if (lane == 0) {
    s_val[wave] = bv;
    s_idx[wave] = bi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float fv = s_val[0];
    int32_t fi = s_idx[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (Better(s_val[w], s_idx[w], fv, fi)) {
        fv = s_val[w];
        fi = s_idx[w];
      }
    }
    partials[blockIdx.x] = {fv, fi};
  }
}

__global__ void ArgmaxStage2Wave64Kernel(const ValIdx* __restrict__ partials,
                                         int nblocks,
                                         int64_t* __restrict__ out) {
  float bv = -INFINITY;
  int32_t bi = INT32_MAX;
  for (int i = static_cast<int>(threadIdx.x); i < nblocks; i += kWaveSize) {
    const ValIdx p = partials[i];
    if (Better(p.val, p.idx, bv, bi)) {
      bv = p.val;
      bi = p.idx;
    }
  }
  Wave64ReduceMax(bv, bi);
  if (threadIdx.x == 0) {
    *out = static_cast<int64_t>(bi);
  }
}

}  // namespace infini::ops::metax_argmax_detail

namespace infini::ops {

template <>
class Operator<Argmax, Device::Type::kMetax> : public Argmax {
 public:
  Operator(const Tensor input, const std::optional<int64_t> dim,
           const bool keepdim, Tensor out)
      : Argmax{input, dim, keepdim, out}, numel_{input.numel()} {
    assert(!dim.has_value() && !keepdim &&
           "`MetaxArgmax` currently supports only flattened reduction");
    assert(input.IsContiguous() && "`MetaxArgmax` requires contiguous input");
    assert(input.numel() > 0 && input.numel() <= INT_MAX &&
           "`MetaxArgmax` input size must fit in a positive `int`");
    assert(out.numel() == 1 && out.dtype() == DataType::kInt64 &&
           "`MetaxArgmax` requires one `int64` output value");
    assert(input.device() == out.device() &&
           "`MetaxArgmax` input and output must be on the same device");
  }

  bool capture_safe() const override { return true; }

  std::size_t workspace_size_in_bytes() const override {
    return static_cast<std::size_t>(metax_argmax_detail::kMaxBlocks) *
           sizeof(metax_argmax_detail::ValIdx);
  }

  void operator()(const Tensor input, const std::optional<int64_t> dim,
                  const bool keepdim, Tensor out) const override {
    (void)dim;
    (void)keepdim;
    auto stream = static_cast<Runtime<Device::Type::kMetax>::Stream>(
        stream_ ? stream_ : nullptr);
    const std::size_t req_ws = workspace_size_in_bytes();
    void* ws = workspace_;
    if (ws == nullptr || workspace_size_in_bytes_ < req_ws) {
      auto* self = const_cast<Operator<Argmax, Device::Type::kMetax>*>(this);
      ws = self->fallback_.Allocate(req_ws);
      self->workspace_ = ws;
      self->workspace_size_in_bytes_ = req_ws;
    }
    auto* partials = reinterpret_cast<metax_argmax_detail::ValIdx*>(ws);
    auto* out_ptr = static_cast<int64_t*>(out.data());
    const int n_i = static_cast<int>(numel_);

    const bool bf16_vec8 =
        (input_type_ == DataType::kBFloat16) && ((numel_ & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(input.data()) & 15u) == 0u);
    if (bf16_vec8) {
      const int n4 = n_i >> 3;
      const int blocks =
          std::max(1, std::min(metax_argmax_detail::kMaxBlocks,
                               (n4 + metax_argmax_detail::kThreads - 1) /
                                   metax_argmax_detail::kThreads));
      metax_argmax_detail::ArgmaxStage1Bf16Vec8Kernel<<<
          blocks, metax_argmax_detail::kThreads, 0, stream>>>(
          reinterpret_cast<const uint4*>(input.data()), partials, n4);
      metax_argmax_detail::ArgmaxStage2Wave64Kernel<<<
          1, metax_argmax_detail::kWaveSize, 0, stream>>>(partials, blocks,
                                                          out_ptr);
      return;
    }

    const int blocks =
        std::max(1, std::min(metax_argmax_detail::kMaxBlocks,
                             (n_i + metax_argmax_detail::kThreads - 1) /
                                 metax_argmax_detail::kThreads));
    DispatchFunc<Device::Type::kMetax,
                 ConcatType<FloatTypes, ReducedFloatTypes>>(
        input_type_,
        [&](auto dtype_tag) {
          using T = typename decltype(dtype_tag)::type;
          metax_argmax_detail::ArgmaxStage1GenericKernel<T>
              <<<blocks, metax_argmax_detail::kThreads, 0, stream>>>(
                  static_cast<const T*>(input.data()), partials, n_i);
        },
        "MetaxArgmax::operator()");
    metax_argmax_detail::ArgmaxStage2Wave64Kernel<<<
        1, metax_argmax_detail::kWaveSize, 0, stream>>>(partials, blocks,
                                                        out_ptr);
  }

 private:
  std::size_t numel_{0};
  mutable CudaDeviceBuffer<Runtime<Device::Type::kMetax>> fallback_;
};

}  // namespace infini::ops

#endif
