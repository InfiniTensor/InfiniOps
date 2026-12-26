#pragma once
#include "../../../common/aten/operators/gpu/norms.h"

namespace infini::ops::hygon_qkr {
using aten_ops::gpu::RmsRows;
// Token and head strides are independent in a slice of packed QKV.
// Attention can return a head-major cotangent even for token-major Q/K.
struct Projection : RmsRows {
  int token_stride;
  int dy_token_stride = 0;
  int dy_pitch = 0;

  bool flat() const {
    return token_stride == 1LL * heads * pitch &&
           (!dy || (dy_pitch == width && dy_token_stride == heads * width));
  }
};
bool supported_device(int index);
void launch(Projection q, Projection k, float *partial, void *stream);
} // namespace infini::ops::hygon_qkr
