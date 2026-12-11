// CUDA launcher from InfiniOps 1ca4777610d77e9063fffdb975ab35da8466104d.
#include "submission.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "recurrent_gated_delta_rule_legacy_kernel.cuh"

#include <stdexcept>

namespace infini::ops::nvidia_recurrent_delta {
namespace {

template <bool ClearInvalidOutput, typename Data, typename Gate, size_t D>
__global__ void kernel(const Data* q, const Data* k, const Data* v,
                       const Gate* g, const Gate* beta, Data* state,
                       const void* initial_indices, const void* final_indices,
                       Data* out, Data* final_state, Layout p) {
  extern __shared__ float shared[];
  recurrentGatedDeltaRuleIndexedPoolWarpKernel<ClearInvalidOutput, Data, Gate, float, D, D, 8>(
      out, state, final_state, q, k, v, g, beta, initial_indices, final_indices,
      p.initial_i64, p.final_i64, p.norm, p.indexed, p.pool, p.Hk, p.ratio,
      p.s[8][0], p.s[8][1], p.s[8][2], p.s[5][0], p.s[5][1], p.s[5][2],
      p.s[5][3], p.s[9][0], p.s[9][1], p.s[9][2], p.s[9][3], p.s[0][0],
      p.s[0][1], p.s[0][2], p.s[1][0], p.s[1][1], p.s[1][2], p.s[2][0],
      p.s[2][1], p.s[2][2], p.s[3][0], p.s[3][1], p.s[3][2], p.s[4][0],
      p.s[4][1], p.s[4][2], shared);
}

template <bool ClearInvalidOutput, typename Data, typename Gate, std::size_t D>
void launch(cudaStream_t stream, const Geometry &geometry, const Layout &layout,
            const Buffers &p) {
  const dim3 grid(static_cast<unsigned int>(geometry.batch),
                  static_cast<unsigned int>(geometry.value_heads), D / 8);
  kernel<ClearInvalidOutput, Data, Gate, D><<<grid, 256, (D * 3 + 256 + 1) * sizeof(float), stream>>>(
      static_cast<const Data *>(p[0]), static_cast<const Data *>(p[1]),
      static_cast<const Data *>(p[2]), static_cast<const Gate *>(p[3]),
      static_cast<const Gate *>(p[4]), static_cast<Data *>(const_cast<void *>(p[5])),
      p[6], p[7], static_cast<Data *>(const_cast<void *>(p[8])),
      static_cast<Data *>(const_cast<void *>(p[9])), layout);
}

template <bool ClearInvalidOutput, typename Data, typename Gate>
void dimension(cudaStream_t stream, const Geometry &geometry, const Layout &layout,
               const Buffers &buffers) {
  if (geometry.dimension == 64)
    launch<ClearInvalidOutput, Data, Gate, 64>(stream, geometry, layout, buffers);
  else
    launch<ClearInvalidOutput, Data, Gate, 128>(stream, geometry, layout, buffers);
}

template <bool ClearInvalidOutput, typename Data>
void gate(cudaStream_t stream, const Geometry &geometry, const Layout &layout, const Buffers &buffers) {
  switch (geometry.gate_dtype) {
    case DataType::kFloat16:
      dimension<ClearInvalidOutput, Data, half>(stream, geometry, layout, buffers);
      break;
    case DataType::kBFloat16:
      dimension<ClearInvalidOutput, Data, __nv_bfloat16>(stream, geometry, layout, buffers);
      break;
    case DataType::kFloat32:
      dimension<ClearInvalidOutput, Data, float>(stream, geometry, layout, buffers);
      break;
    default:
      throw std::invalid_argument("recurrent delta gate dtype unsupported");
  }
}

template <bool ClearInvalidOutput>
void submit_kernel(cudaStream_t stream, const Geometry &geometry, const Layout &layout,
                   const Buffers &buffers) {
  if (!geometry.batch) return;
  switch (geometry.data_dtype) {
    case DataType::kFloat16:
      gate<ClearInvalidOutput, half>(stream, geometry, layout, buffers);
      break;
    case DataType::kBFloat16:
      gate<ClearInvalidOutput, __nv_bfloat16>(stream, geometry, layout, buffers);
      break;
    case DataType::kFloat32:
      gate<ClearInvalidOutput, float>(stream, geometry, layout, buffers);
      break;
    default:
      throw std::invalid_argument("recurrent delta data dtype unsupported");
  }
  if (cudaPeekAtLastError() != cudaSuccess)
    throw std::runtime_error("recurrent delta CUDA launch failed");
}

} // namespace

void check_device(int device_index) {
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess)
    throw std::runtime_error("recurrent delta device query failed");
  if (current != device_index)
    throw std::invalid_argument("recurrent delta owner device mismatch");
}

void submit(cudaStream_t stream, const Geometry &geometry, const Layout &layout,
            const Buffers &buffers) {
  submit_kernel<false>(stream, geometry, layout, buffers);
}

#ifdef INFINIOPS_NVIDIA_RECURRENT_DELTA_FROZEN_PROFILE
void submit_legacy(cudaStream_t stream, const Geometry &geometry, const Layout &layout,
                   const Buffers &buffers) {
  submit_kernel<true>(stream, geometry, layout, buffers);
}
#endif

} // namespace infini::ops::nvidia_recurrent_delta
