// CUDA kernel from InfiniOps 1ca4777610d77e9063fffdb975ab35da8466104d.
#include "submission.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>

namespace infini::ops::nvidia_delta_gating {
namespace {

template <typename T>
__global__ void kernel(const T* A, const T* a, const T* b, const T* dt,
                       float* g, float* betao, Layout p) {
  const size_t linear =
      static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (linear >= p.total) return;
  const size_t h = linear % p.hidden, s = (linear / p.hidden) % p.seq;
  const size_t batch = linear / p.hidden / p.seq;
  ptrdiff_t offsets[6];
  for (int i = 0; i < 6; ++i)
    offsets[i] = static_cast<ptrdiff_t>(batch) * p.strides[i][0] +
                 static_cast<ptrdiff_t>(s) * p.strides[i][1] +
                 static_cast<ptrdiff_t>(h) * p.strides[i][2];
  const float x = static_cast<float>(a[offsets[1]]) +
                  static_cast<float>(dt[h * p.strides[3][0]]);
  const float bx = p.beta * x;
  const float softplus = bx <= p.threshold ? log1pf(expf(bx)) / p.beta : x;
  g[offsets[4]] = -expf(static_cast<float>(A[h * p.strides[0][0]])) * softplus;
  const float bv = static_cast<float>(b[offsets[2]]);
  const float z = expf(bv >= 0 ? -bv : bv);
  betao[offsets[5]] = bv >= 0 ? 1.0f / (1.0f + z) : z / (1.0f + z);
}

template <typename T>
void launch(dim3 grid, cudaStream_t stream, const Layout &layout,
            const void *a_log, const void *a, const void *b, const void *dt_bias,
            float *g, float *beta_output) {
  kernel<T><<<grid, block_size, 0, stream>>>(static_cast<const T *>(a_log),
      static_cast<const T *>(a), static_cast<const T *>(b), static_cast<const T *>(dt_bias),
      g, beta_output, layout);
}

} // namespace

void check_device(int device_index) {
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess)
    throw std::runtime_error("gating device query failed");
  if (current != device_index)
    throw std::invalid_argument("gating owner device mismatch");
}

void submit(cudaStream_t stream, DataType dtype, const Layout &layout,
            const void *a_log, const void *a, const void *b, const void *dt_bias,
            float *g, float *beta_output) {
  if (!layout.total) return;
  const dim3 grid(static_cast<unsigned int>(layout.total / block_size + (layout.total % block_size != 0)));
  switch (dtype) {
    case DataType::kFloat32:
      launch<float>(grid, stream, layout, a_log, a, b, dt_bias, g, beta_output);
      break;
    case DataType::kFloat16:
      launch<half>(grid, stream, layout, a_log, a, b, dt_bias, g, beta_output);
      break;
    case DataType::kBFloat16:
      launch<__nv_bfloat16>(grid, stream, layout, a_log, a, b, dt_bias, g, beta_output);
      break;
    default:
      throw std::invalid_argument("gating dtype unsupported");
  }
  if (cudaPeekAtLastError() != cudaSuccess)
    throw std::runtime_error("gating CUDA launch failed");
}

} // namespace infini::ops::nvidia_delta_gating
