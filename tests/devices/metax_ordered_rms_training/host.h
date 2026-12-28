// Test-only MACA declarations. No vendor SDK or accelerator is used.
#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
#define __global__
#define __device__
#define __shared__ static
#define __forceinline__ inline
#define __syncthreads() ((void)0)
#define __shfl_xor_sync(mask, v, step, n) (v)
struct Index { unsigned x; };
constexpr Index blockIdx{0}, threadIdx{0}, gridDim{1}, blockDim{1};
float __uint_as_float(unsigned word) {
  float v;
  std::memcpy(&v, &word, 4);
  return v;
}
unsigned __float_as_uint(float v) {
  unsigned u;
  std::memcpy(&u, &v, 4);
  return u;
}
using mcStream_t = void *;
using mcCtx_t = void *;
constexpr int mcSuccess = 0;
int mcGetDevice(int *d) { *d = 0; return 0; }
int mcCtxGetCurrent(mcCtx_t *c) { *c = reinterpret_cast<void *>(1); return 0; }
int mcCtxGetId(mcCtx_t, unsigned long long *id) { *id = 1; return 0; }
int mcStreamGetCtx(mcStream_t s, mcCtx_t *c) { *c = s; return 0; }
int mcDevicePrimaryCtxRetain(...) { return 1; }
int mcDevicePrimaryCtxRelease(...) { return 1; }
int mcDevicePrimaryCtxGetState(...) { return 1; }
int mcCtxPopCurrent(...) { return 1; }
int mcCtxPushCurrent(...) { return 1; }
int mcGetLastError() { return 0; }
const char *mcGetErrorString(int) { return ""; }
