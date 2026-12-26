#pragma once
// Private host API spellings used by the MetaX 2.8 C10 stream headers.
// These map directly to MACA declarations. No CUDA runtime is linked.
#include <mcr/mc_runtime.h>
#define cudaStream_t mcStream_t
#define cudaError_t mcError_t
#define cudaSuccess mcSuccess
#define cudaMemcpyKind mcMemcpyKind
#define cudaMemcpyAsync mcMemcpyAsync
#define cudaErrorNotReady mcErrorNotReady
#define cudaGetErrorString mcGetErrorString
#define cudaGetLastError mcGetLastError
#define cudaStreamQuery mcStreamQuery
#define cudaStreamSynchronize mcStreamSynchronize
#define cudaStreamGetPriority mcStreamGetPriority
#define cudaDeviceGetStreamPriorityRange mcDeviceGetStreamPriorityRange
