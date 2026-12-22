#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "flash_common.h"
#include "infini_flash_cuda.h"

namespace infini::ops::nvidia_flashattention {
namespace {
// The pinned FA backward implementation emits one dK/dV per query head.
// Each output is reduced once, in group order with FP32 accumulation.
template <class T>
__global__ void merge_heads(const T* __restrict__ dk, const T* __restrict__ dv,
                            T* __restrict__ out_k, T* __restrict__ out_v,
                            int n, int width, int group) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  auto read = (i / width) * group * width + (i % width);
  float sk = 0.f, sv = 0.f;
  for (int j = 0; j < group; ++j) {
    sk += static_cast<float>(dk[read + j * width]);
    sv += static_cast<float>(dv[read + j * width]);
  }
  out_k[i] = static_cast<T>(sk);
  out_v[i] = static_cast<T>(sv);
}

template <class T>
void merge(const infini_ops_flash::Flash_bwd_params& p, void* dk, void* dv, int keys,
           cudaStream_t stream) {
  const int n = keys * p.h_k * p.d;
  constexpr int block = 256;
  merge_heads<T><<<(n - 1) / block + 1, block, 0, stream>>>(
      static_cast<const T*>(p.dk_ptr), static_cast<const T*>(p.dv_ptr),
      static_cast<T*>(dk), static_cast<T*>(dv), n, p.d, p.h_h_k_ratio);
  INFINI_FLASH_CUDA_CHECK(cudaGetLastError());
}
}  // namespace

void merge_grouped_gradients(const infini_ops_flash::Flash_bwd_params& p,
                             void* dk, void* dv, int keys, cudaStream_t stream) {
  if (p.is_bf16) merge<__nv_bfloat16>(p, dk, dv, keys, stream);
  else merge<__half>(p, dk, dv, keys, stream);
}
}  // namespace infini::ops::nvidia_flashattention
