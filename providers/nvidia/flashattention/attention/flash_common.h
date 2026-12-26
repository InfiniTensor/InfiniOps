#pragma once

#include <cuda_runtime.h>

#include "flash.h"
#include <infini/ops/runtime.h>

namespace infini::ops::nvidia_flashattention {

struct DeviceScope {
  int previous;
  explicit DeviceScope(int device);
  ~DeviceScope();
};

// Non-overlapping strided rows are valid regardless of logical axis order.
// Singleton axes may have zero stride; the innermost element stride is one.
bool plain_layout(Tensor t, int dimensions);
bool vector_aligned(Tensor t);

#ifdef INFINIOPS_NVIDIA_FLASH_RESTRICTED
bool built_variant(int bin, DataType dtype);
#endif

// Fixed FA specializations only: paged varlen and KV-cache share split-KV;
// packed, nonpaged varlen must retain the separate forward kernel family.
#ifdef INFINIOPS_NVIDIA_FLASH_TRAINING
void merge_grouped_gradients(const infini_ops_flash::Flash_bwd_params&,
                             void* dk, void* dv, int keys, cudaStream_t stream);
void launch_backward(infini_ops_flash::Flash_bwd_params& p, cudaStream_t stream);
#endif
void launch_splitkv(infini_ops_flash::Flash_fwd_params& p, cudaStream_t stream);
void launch_varlen(infini_ops_flash::Flash_fwd_params& p, cudaStream_t stream);

}  // namespace infini::ops::nvidia_flashattention
