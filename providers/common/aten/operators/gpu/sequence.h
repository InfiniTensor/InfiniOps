#pragma once
namespace infini::ops::aten_ops::gpu {
using Raw = unsigned short;
struct DeltaGateArgs {
  int tokens, heads;
  float beta, threshold;
  const Raw *a, *b, *log_weight, *bias;
  float *decay, *rate;
  const float *dg, *dbeta;
  Raw *da, *db, *dlog, *dbias;
};
void delta_gate(DeltaGateArgs args);

struct Convolution {
  int tokens, channels, token_stride, channel_stride;
  const Raw *input, *weight, *dy;
  Raw *output, *dw;
};
void depthwise(Convolution args);
void inverse_rows(const float *x, float *y, int batch, int width);
} // namespace infini::ops::aten_ops::gpu
