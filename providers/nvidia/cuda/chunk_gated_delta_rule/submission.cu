// CUDA launcher from InfiniOps 1ca4777610d77e9063fffdb975ab35da8466104d.
#include "submission.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <infini/rt/nvidia/data_type_.h>

namespace infini::ops::chunk_native_detail {
using infini::rt::cuda_bfloat16;
}
#include "chunk_gated_delta_rule_legacy_kernel.cuh"

#include <stdexcept>

namespace infini::ops::nvidia_chunk_delta {
namespace {

using chunk_native_detail::chunkGatedDeltaRuleRecurrentKernel;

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

template <typename Data, typename Gate, std::size_t D>
void launch(cudaStream_t stream, float *workspace, const Geometry &geometry,
            const Layout &layout, const Buffers &p) {
  const dim3 grid(static_cast<unsigned int>(geometry.requests),
                  static_cast<unsigned int>(geometry.value_heads), 1);
  kernel<Data, Gate, D><<<grid, D, 0, stream>>>(
      workspace, static_cast<const Data *>(p[0]), static_cast<const Data *>(p[1]),
      static_cast<const Data *>(p[2]), static_cast<const Gate *>(p[3]),
      static_cast<const Gate *>(p[4]), static_cast<Data *>(const_cast<void *>(p[5])),
      p[6], p[7], p[8], static_cast<Data *>(const_cast<void *>(p[9])),
      static_cast<Data *>(const_cast<void *>(p[10])), layout);
}

template <typename Data, typename Gate>
void dimension(cudaStream_t stream, float *workspace, const Geometry &geometry,
               const Layout &layout, const Buffers &buffers) {
  if (geometry.dimension == 64)
    launch<Data, Gate, 64>(stream, workspace, geometry, layout, buffers);
  else
    launch<Data, Gate, 128>(stream, workspace, geometry, layout, buffers);
}

template <typename Data>
void gate(cudaStream_t stream, float *workspace, const Geometry &geometry,
          const Layout &layout, const Buffers &buffers) {
  switch (geometry.gate_dtype) {
    case DataType::kFloat16:
      dimension<Data, half>(stream, workspace, geometry, layout, buffers);
      break;
    case DataType::kBFloat16:
      dimension<Data, __nv_bfloat16>(stream, workspace, geometry, layout, buffers);
      break;
    case DataType::kFloat32:
      dimension<Data, float>(stream, workspace, geometry, layout, buffers);
      break;
    default:
      throw std::invalid_argument("chunk delta gate dtype unsupported");
  }
}

} // namespace

void check_device(int device_index) {
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess)
    throw std::runtime_error("chunk delta device query failed");
  if (current != device_index)
    throw std::invalid_argument("chunk delta owner device mismatch");
}

void submit(cudaStream_t stream, float *workspace, const Geometry &geometry,
            const Layout &layout, const Buffers &buffers) {
  if (!geometry.requests) return;
  switch (geometry.data_dtype) {
    case DataType::kFloat16:
      gate<half>(stream, workspace, geometry, layout, buffers);
      break;
    case DataType::kBFloat16:
      gate<__nv_bfloat16>(stream, workspace, geometry, layout, buffers);
      break;
    case DataType::kFloat32:
      gate<float>(stream, workspace, geometry, layout, buffers);
      break;
    default:
      throw std::invalid_argument("chunk delta data dtype unsupported");
  }
  if (cudaPeekAtLastError() != cudaSuccess)
    throw std::runtime_error("chunk delta CUDA launch failed");
}

} // namespace infini::ops::nvidia_chunk_delta
