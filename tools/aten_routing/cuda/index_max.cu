// Single-block reduction for short contiguous vectors. The caller owns the
// index buffer, including its integer width. No temporary tensor is needed.
#include <infini/ops/runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <climits>
#include <cstdint>

namespace infini::ops::aten_ops {
namespace {
constexpr int threads = 256;
constexpr int items_per_thread = 8;

struct Candidate {
  float value;
  int index;
};

struct FirstMaximum {
  __device__ Candidate operator()(Candidate a, Candidate b) const {
    // Like ATen argmax, prefer the first NaN, then the first equal maximum.
    if (isnan(a.value) != isnan(b.value)) return isnan(a.value) ? a : b;
    if (a.value > b.value) return a;
    if (a.value < b.value) return b;
    return a.index < b.index ? a : b;
  }
};

template<class T, class Index>
__global__ void index_max(const T *input, int width, Index *out) {
  using Reduce = cub::BlockReduce<Candidate, threads>;
  __shared__ typename Reduce::TempStorage storage;
  Candidate best{-CUDART_INF_F, INT_MAX};
  for (int i = threadIdx.x; i < width; i += threads)
    best = FirstMaximum{}(best, {static_cast<float>(input[i]), i});
  const auto winner = Reduce(storage).Reduce(best, FirstMaximum{});
  if (threadIdx.x == 0) *out = winner.index;
}

template<class T>
void submit(const Tensor &input, const Tensor &out) {
  const auto stream = c10::cuda::getCurrentCUDAStream(input.device().index()).stream();
  const auto *x = static_cast<const T *>(input.data());
  const int width = static_cast<int>(input.size(0));
  auto *dst = const_cast<void *>(out.data());
  if (out.dtype() == DataType::kInt32)
    index_max<<<1, threads, 0, stream>>>(x, width, static_cast<std::int32_t *>(dst));
  else
    index_max<<<1, threads, 0, stream>>>(x, width, static_cast<std::int64_t *>(dst));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace

bool try_vector_argmax(const Tensor &input, const Tensor &out) {
  if (input.ndim() != 1 || !input.IsContiguous() || !input.size(0) ||
      input.size(0) > threads * items_per_thread ||
      (out.ndim() != 0 && (out.ndim() != 1 || out.size(0) != 1)) ||
      (out.dtype() != DataType::kInt32 && out.dtype() != DataType::kInt64))
    return false;
  switch (input.dtype()) {
    case DataType::kFloat32: submit<float>(input, out); break;
    case DataType::kFloat16: submit<__half>(input, out); break;
    case DataType::kBFloat16: submit<__nv_bfloat16>(input, out); break;
    default: return false;
  }
  return true;
}
} // namespace infini::ops::aten_ops
