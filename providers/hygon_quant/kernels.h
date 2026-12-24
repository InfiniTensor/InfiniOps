#pragma once
#include <hip/hip_runtime_api.h>
namespace hcu {
void quantize(hipStream_t stream, int m, int k, const void* x, void* q,
              float* s);
void dispatch(hipStream_t stream, int m, int h, int k, int e, int first,
              int cap, const int* ids, const void* x, const float* s,
              int* counts, int* slots, void* q, float* scales);
void combine(hipStream_t stream, int m, int h, int k, const float* prob,
             const int* slots, const void* values, const void* shared,
             float* out);
void dequantize(hipStream_t stream, int m, int n, const int* acc,
                const float* sx, const float* sw, void* out);
}  // namespace hcu
