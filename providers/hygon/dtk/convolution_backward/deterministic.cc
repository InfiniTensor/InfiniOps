#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include "deterministic.h"
#include "../../../common/deterministic_convolution_backward/kernels.h"

cudaError_t hygon_deterministic_conv_backward(
    const float *input, const float *weight, const float *dy,
    float *dx, int dx_count, float *dw, int dw_count, float *db,
    HygonConvGeometry v, cudaStream_t stream) {
  Geometry g{v.batch, v.cin, v.cout, v.h, v.w, v.oh, v.ow, v.kh, v.kw,
             v.sh, v.sw, v.ph, v.pw, v.depthwise};
  if (dx) {
    const int blocks = std::min(65535, (dx_count - 1) / reduction_threads + 1);
    deterministic_input_gradient<<<blocks, reduction_threads, 0, stream>>>(
        weight, dy, dx, g, dx_count);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  if (db) {
    deterministic_weight_gradient<true><<<std::min(65535, g.cout), reduction_threads, 0, stream>>>(
        nullptr, dy, db, g, g.cout);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  if (dw) {
    deterministic_weight_gradient<<<std::min(65535, dw_count), reduction_threads, 0, stream>>>(
        input, dy, dw, g, dw_count);
    return cudaGetLastError();
  }
  return cudaSuccess;
}
