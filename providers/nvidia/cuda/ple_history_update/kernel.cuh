// Adapted from InfiniOps 4d32ac4, src/native/cuda/ops/ple_history_update/kernel.cuh.
#pragma once

namespace infini::ops::nvidia::ple_history_update {

// Each request reads row init_indices[request] and writes row
// final_indices[request]. With init == final the row shifts left by
// `sequence`, reading only indices above the one being written, so the
// history pointers are deliberately not __restrict__.
template <int kBlockSize>
__global__ void PleHistoryUpdateKernel(int64_t* history,
                                       const int64_t* __restrict__ ids,
                                       const void* __restrict__ init_indices,
                                       const void* __restrict__ final_indices,
                                       bool indices_i64, int64_t batch,
                                       int64_t width, int64_t sequence,
                                       int64_t pool) {
  const int64_t request =
      static_cast<int64_t>(blockIdx.x) * kBlockSize + threadIdx.x;
  if (request >= batch) return;
  const int64_t read = indices_i64
                           ? static_cast<const int64_t*>(init_indices)[request]
                           : static_cast<const int32_t*>(init_indices)[request];
  const int64_t write =
      indices_i64 ? static_cast<const int64_t*>(final_indices)[request]
                  : static_cast<const int32_t*>(final_indices)[request];
  if (read < 0 || read >= pool || write < 0 || write >= pool) return;
  const int64_t* source = history + read * width;
  int64_t* row = history + write * width;
  const int64_t* tokens = ids + request * sequence;
  if (sequence >= width) {
    for (int64_t i = 0; i < width; ++i) row[i] = tokens[sequence - width + i];
    return;
  }
  for (int64_t i = 0; i + sequence < width; ++i) row[i] = source[i + sequence];
  for (int64_t i = 0; i < sequence; ++i) row[width - sequence + i] = tokens[i];
}

} // namespace infini::ops::nvidia::ple_history_update
