#pragma once

struct Geometry {
  int batch, cin, cout, h, w, oh, ow, kh, kw;
  int sh, sw, ph, pw;
  bool depthwise;
};

constexpr int reduction_threads = 256;

__global__ void deterministic_input_gradient(
    const float *weight, const float *dy, float *dx, Geometry g, int count) {
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += static_cast<long long>(gridDim.x) * blockDim.x) {
    const int x = i % g.w, y = i / g.w % g.h;
    const int ic = i / (g.w * g.h) % g.cin, n = i / (g.w * g.h * g.cin);
    const int ty = y + g.ph, tx = x + g.pw;
    const int y_start = ty < g.kh ? 0 : (ty - g.kh) / g.sh + 1;
    const int x_start = tx < g.kw ? 0 : (tx - g.kw) / g.sw + 1;
    const int y_end = min(g.oh - 1, ty / g.sh), x_end = min(g.ow - 1, tx / g.sw);
    float sum = 0.0f;
    const int first = g.depthwise ? ic : 0;
    const int end = g.depthwise ? ic + 1 : g.cout;
    for (int oc = first; oc < end; ++oc)
      for (int oy = y_start; oy <= y_end; ++oy)
        for (int ox = x_start; ox <= x_end; ++ox) {
          const int fy = ty - oy * g.sh, fx = tx - ox * g.sw;
          sum = fmaf(weight[((g.depthwise ? ic : oc * g.cin + ic) * g.kh + fy) * g.kw + fx],
                     dy[((n * g.cout + oc) * g.oh + oy) * g.ow + ox], sum);
        }
    dx[i] = sum;
  }
}

template<bool Bias = false>
__global__ void deterministic_weight_gradient(
    const float *input, const float *dy, float *dw, Geometry g, int count) {
  __shared__ float partial[reduction_threads];
  const int lane = threadIdx.x;
  const int positions = g.batch * g.oh * g.ow;
  for (long long i = blockIdx.x; i < count; i += gridDim.x) {
    const int fx = i % g.kw, fy = i / g.kw % g.kh;
    const int ic = i / (g.kw * g.kh) % g.cin;
    const int oc = Bias ? int(i) : (g.depthwise ? ic : i / (g.kw * g.kh * g.cin));
    float sum = 0.0f;
    for (long long j = lane; j < positions; j += reduction_threads) {
      const int ox = j % g.ow, oy = j / g.ow % g.oh, n = j / (g.ow * g.oh);
      if constexpr (Bias) {
        sum += dy[((n * g.cout + oc) * g.oh + oy) * g.ow + ox];
        continue;
      }
      const long long y = static_cast<long long>(oy) * g.sh - g.ph + fy;
      const long long x = static_cast<long long>(ox) * g.sw - g.pw + fx;
      if (y >= 0 && y < g.h && x >= 0 && x < g.w)
        sum = fmaf(input[((n * g.cin + ic) * g.h + y) * g.w + x],
                   dy[((n * g.cout + oc) * g.oh + oy) * g.ow + ox], sum);
    }
    partial[lane] = sum;
    __syncthreads();
    for (int offset = reduction_threads / 2; offset > 0; offset /= 2) {
      if (lane < offset) partial[lane] += partial[lane + offset];
      __syncthreads();
    }
    if (lane == 0) dw[i] = partial[0];
    __syncthreads();
  }
}
