// SPDX-License-Identifier: Apache-2.0
// Copyright contributors to the vLLM project.
// Scale/zero permutations follow vLLM's Marlin utilities:
// https://github.com/vllm-project/vllm/blob/ffc4f08c8ee130d4ea6347c1bf31ffd4f8af28ab/vllm/model_executor/layers/quantization/utils/marlin_utils.py
// Modified for InfiniOps: loading-only CUDA kernels, bit-preserving FP16/BF16 output.
// See repository THIRD_PARTY.txt and LICENSE.
#include "submission.h"
#include "storage.h"
#include "launch.h"

namespace infini::ops::nvidia_marlin {
// These are the byte permutations from the vLLM Marlin utilities cited above; the
// arithmetic keeps FP16/BF16 bit patterns unchanged.
__device__ int scale_source(int i, bool single) {
  if (!single) return (i / 8) + 8 * (i % 8);
  const int j[8] = {0,1,8,9,16,17,24,25};
  return 2*(i/8) + j[i%8];
}
__global__ void scales_reorder(const uint16_t* source, uint16_t* dest, std::size_t count, bool single) {
  const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int block = single ? 32 : 64;
  dest[i] = source[(i/block)*block + scale_source(i%block,single)];
}
__global__ void zeros_reorder(const uint32_t* source, uint32_t* dest, std::size_t words, int n) {
  const std::size_t i = std::size_t(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i >= words) return;
  const int undo[8] = {0,4,1,5,2,6,3,7};
  const int interleave[8] = {0,2,4,6,1,3,5,7};
  const std::size_t row = i/(n/8), col = i%(n/8);
  uint32_t word = 0;
  for (int lane = 0; lane < 8; ++lane) {
    const int permuted = int(col*8) + interleave[lane];
    const int logical = (permuted/64)*64 + scale_source(permuted%64,false);
    const uint32_t raw = source[row*(n/8) + logical/8];
    word |= ((raw >> (4*undo[logical%8])) & 15) << (4*lane);
  }
  dest[i] = word;
}

Parameters::Parameters(const Tensor &scales, ParametersAttrs attrs)
    : attrs_(attrs), device_(scales.device().index()) {
  storage::require(scales.device().type() == Device::Type::kNvidia, "W4 requires one NVIDIA device");
  int sms, shared;
  info(device_, sms, shared);
}

void Parameters::run(cudaStream_t stream, const Tensor &scales, const Tensor *zeros,
                     const Tensor &scales_out, const Tensor *zeros_out) const {
  for (const auto *t : {&scales, zeros, &scales_out, zeros_out})
    storage::address(t, 4);
  for (const auto *t : {&scales, zeros}) {
    storage::disjoint(scales_out, t);
    if (zeros_out) storage::disjoint(*zeros_out, t);
  }
  storage::disjoint(scales_out, zeros_out);
  DeviceGuard guard(device_);
  no_capture(stream);
  const bool single = attrs_.group_size == -1 || attrs_.group_size >= attrs_.k;
  scales_reorder<<<(scales.numel()+255)/256,256,0,stream>>>(
      static_cast<const uint16_t*>(scales.data()),static_cast<uint16_t*>(const_cast<void *>(scales_out.data())),
      scales.numel(),single);
  check(cudaGetLastError(), "W4 scale permutation");
  if (attrs_.scheme == 0) {
    zeros_reorder<<<(zeros->numel()+255)/256,256,0,stream>>>(
        static_cast<const uint32_t*>(zeros->data()),static_cast<uint32_t*>(const_cast<void *>(zeros_out->data())),
        zeros->numel(),attrs_.n);
    check(cudaGetLastError(), "W4 AWQ zero permutation");
  }
}
} // namespace infini::ops::nvidia_marlin
