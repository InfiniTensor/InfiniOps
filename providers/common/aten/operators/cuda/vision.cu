#include "../gpu/vision.h"
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#define GPU_STREAM() c10::cuda::getCurrentCUDAStream().stream()
#define GPU_CHECK() C10_CUDA_KERNEL_LAUNCH_CHECK()
#include "../gpu/vision.inl"
#include "../gpu/attention.inl"
#include "../gpu/sequence.inl"
#include "../gpu/patch.inl"
