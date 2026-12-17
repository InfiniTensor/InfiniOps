#ifndef INFINI_OPS_MOORE_COPY_BATCH_KERNEL_CUH_
#define INFINI_OPS_MOORE_COPY_BATCH_KERNEL_CUH_

#include <musa_runtime.h>

namespace infini::ops {
namespace moore_copy_batch_detail {
struct Copy {
  const uint8_t* input;
  uint8_t* output;
  size_t bytes;
};
// Keep descriptors in launch arguments; no device pointer table is needed.
struct Batch {
  Copy copies[64];
};

__global__ void Run(Batch batch);
__global__ void RunIndexed(Batch batch, const int64_t* indices);

}  // namespace moore_copy_batch_detail

}  // namespace infini::ops
#endif
