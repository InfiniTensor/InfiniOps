#pragma once
#include <cuda_runtime_api.h>
struct HygonConvGeometry {
  int batch, cin, cout, h, w, oh, ow, kh, kw, sh, sw, ph, pw;
  bool depthwise;
};
cudaError_t hygon_deterministic_conv_backward(const float *, const float *, const float *,
    float *, int, float *, int, float *, HygonConvGeometry, cudaStream_t);
