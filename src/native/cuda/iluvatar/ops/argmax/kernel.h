#ifndef INFINI_OPS_ILUVATAR_ARGMAX_KERNEL_H_
#define INFINI_OPS_ILUVATAR_ARGMAX_KERNEL_H_

#include <memory>
#include <stdexcept>

#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/argmax/kernel.h"

namespace infini::ops {
namespace ilu_argmax {

// Convert FP32 to unsigned order, coalescing signed zeros and all NaNs.
// The first NaN wins, otherwise equal values select the lowest column.
static __device__ __forceinline__ unsigned Key(float x) {
  auto bits = __float_as_uint(x);
  const auto magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u) return 0xffffffffu;
  if (!magnitude) return 0x80000000u;
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

static __device__ __forceinline__ void WarpMax(unsigned& key, int& idx) {
#pragma unroll
  for (int d = 16; d; d >>= 1) {
    const auto k = __shfl_down_sync(0xffffffffu, key, d, 32);
    const auto i = __shfl_down_sync(0xffffffffu, idx, d, 32);
    if (k > key || (k == key && i < idx)) {
      key = k;
      idx = i;
    }
  }
}

static __global__ void RowMax(const float* in, int cols, int64_t* out) {
  __shared__ unsigned keys[8];
  __shared__ int indices[8];
  const int t = threadIdx.x;
  const size_t row = blockIdx.x;
  in += row * cols;
  unsigned best = 0;
  int index = INT_MAX;
#pragma unroll 4
  for (unsigned j = t; j < static_cast<unsigned>(cols); j += 256) {
    const auto k = Key(in[j]);
    if (k > best) {
      best = k;
      index = static_cast<int>(j);
    }
  }
  WarpMax(best, index);
  if (!(t & 31)) {
    keys[t / 32] = best;
    indices[t / 32] = index;
  }
  __syncthreads();
  if (t < 32) {
    best = t < 8 ? keys[t] : 0;
    index = t < 8 ? indices[t] : INT_MAX;
    WarpMax(best, index);
    if (!t) out[row] = index;
  }
}
}  // namespace ilu_argmax

template <>
class Operator<Argmax, Device::Type::kIluvatar> : public Argmax {
  using Flat = CudaArgmax<Runtime<Device::Type::kIluvatar>>;
  std::unique_ptr<Flat> flat_;

 public:
  static bool supports(const Tensor input, std::optional<int64_t> dim,
                       bool keepdim, Tensor out) {
    if (!dim) return Flat::supports(input, dim, keepdim, out);
    return input.ndim() == 2 && (*dim == 1 || *dim == -1) &&
           input.dtype() == DataType::kFloat32 && input.IsContiguous() &&
           input.size(1) > 0 && input.size(1) <= INT_MAX &&
           input.size(0) <= INT_MAX && input.device() == out.device() &&
           out.dtype() == DataType::kInt64 && out.IsContiguous() &&
           out.ndim() == (keepdim ? 2 : 1) && out.size(0) == input.size(0) &&
           (!keepdim || out.size(1) == 1);
  }

  Operator(const Tensor input, std::optional<int64_t> dim, bool keepdim,
           Tensor out)
      : Argmax(input, dim, keepdim, out) {
    if (!dim) {
      flat_ = std::make_unique<Flat>(input, dim, keepdim, out);
      return;
    }
    if (!supports(input, dim, keepdim, out))
      throw std::invalid_argument(
          "Iluvatar row argmax requires a contiguous FP32 matrix and int64 "
          "output");
  }

  bool capture_safe() const override { return true; }
  size_t workspace_size_in_bytes() const override {
    return flat_ ? flat_->workspace_size_in_bytes() : 0;
  }

  void operator()(const Tensor input, std::optional<int64_t> dim, bool keepdim,
                  Tensor out) const override {
    if (flat_) {
      flat_->set_stream(stream_);
      flat_->set_workspace(workspace_);
      flat_->set_workspace_size_in_bytes(workspace_size_in_bytes_);
      (*flat_)(input, dim, keepdim, out);
      return;
    }
    if (!input.size(0)) return;
    ilu_argmax::
        RowMax<<<input.size(0), 256, 0, static_cast<cudaStream_t>(stream_)>>>(
            static_cast<const float*>(input.data()), input.size(1),
            static_cast<int64_t*>(out.data()));
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Iluvatar row argmax launch failed");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ILUVATAR_ARGMAX_KERNEL_H_
