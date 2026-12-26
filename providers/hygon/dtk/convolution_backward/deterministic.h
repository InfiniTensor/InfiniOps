#pragma once
#include <cuda_runtime_api.h>
struct HygonConvGeometry {
  int batch, cin, cout, h, w, oh, ow, kh, kw, sh, sw, ph, pw;
  bool depthwise;
};
cudaError_t hygon_deterministic_conv_backward(const float *, const float *, const float *,
    float *, int, float *, int, float *, HygonConvGeometry, cudaStream_t);

// Called after supports() has checked dense contiguous FP32, dilation and
// forward geometry. Every input pixel must belong to exactly one patch.
inline bool hygon_rgb_patches(HygonConvGeometry g) {
  const int positions = g.oh * g.ow;
  return !g.depthwise && g.batch == 1 && g.cin == 3 &&
         g.kh == 14 && g.kw == 14 && g.sh == 14 && g.sw == 14 &&
         g.ph == 0 && g.pw == 0 && g.h % 14 == 0 && g.w % 14 == 0 &&
         positions >= 256 && positions <= 4096 && g.cout >= 512 && g.cout <= 2048;
}
