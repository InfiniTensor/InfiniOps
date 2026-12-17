#include "kernel.cuh"

namespace infini::ops::moore_copy_batch_detail {

__global__ void Run(Batch batch) {
  const auto copy = batch.copies[blockIdx.y];
  const size_t first = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t step = gridDim.x * blockDim.x;
  if ((reinterpret_cast<uintptr_t>(copy.input) |
       reinterpret_cast<uintptr_t>(copy.output)) %
          alignof(uint4) ==
      0) {
    const auto* input = reinterpret_cast<const uint4*>(copy.input);
    auto* output = reinterpret_cast<uint4*>(copy.output);
    for (size_t i = first; i < copy.bytes / sizeof(uint4); i += step)
      output[i] = input[i];
    const auto tail = copy.bytes / sizeof(uint4) * sizeof(uint4) + first;
    if (tail < copy.bytes) copy.output[tail] = copy.input[tail];
  } else {
    for (size_t i = first; i < copy.bytes; i += step)
      copy.output[i] = copy.input[i];
  }
}

__global__ void RunIndexed(Batch batch, const int64_t* indices) {
  const auto row = blockIdx.x;
  const auto destination = indices[row];
  if (destination < 0) return;
  const auto copy = batch.copies[blockIdx.y];
  for (size_t i = threadIdx.x; i < copy.bytes; i += blockDim.x)
    copy.output[destination * copy.bytes + i] =
        copy.input[row * copy.bytes + i];
}

}  // namespace infini::ops::moore_copy_batch_detail
