#pragma once
#include <infini/ops/contracts/batch_norm_backward_v2.h>

// One block owns a channel. The statistics already include epsilon.
// Use the vendor implementation for its qualified dense training layout.
namespace infini::ops::cuda_style::batch_norm {
namespace {
using BackwardArgs = contracts::BatchNormBackwardV2::Args;

struct Nchw {
  std::size_t n, c, h, w;
  explicit Nchw(const Tensor &x)
      : n(x.stride(0)), c(x.stride(1)), h(x.stride(2)), w(x.stride(3)) {}
  __device__ std::size_t offset(std::size_t i, int channel, int height, int width) const {
    return (i / width / height) * n + channel * c + (i / width % height) * h + (i % width) * w;
  }
};

constexpr int threads = 256;
// For dense spatial planes tiled by whole blocks, every lane walks the
// same channel in consecutive batches. Advance all three offsets without
// per-element division. The strided path retains the same reduction order.
template<bool Dense, bool WriteInput>
__global__ void reduce_channels(const float *x, Nchw sx, const float *dy, Nchw sy,
                                int height, int width, int count, int batch_stride,
                                const float *mean, std::size_t sm, const float *inv, std::size_t si,
                                const float *weight, std::size_t sg, float *dx, Nchw sd,
                                float *dw, std::size_t sw, float *db, std::size_t sb) {
  __shared__ float2 sums[threads];
  const int c = blockIdx.x, t = threadIdx.x;
  // Normalize before multiplying by dy. The unscaled dot product can
  // overflow even when both the normalized gradient and its sum are finite.
  const float scale = (WriteInput || dw) ? inv[c * si] : 0.f;
  const int plane = height * width;
  const int step = Dense ? plane : count;
  float2 total = {0, 0};
  for (std::size_t base = 0, start = c * plane; base < count; base += step, start += batch_stride) {
    for (std::size_t i = t; i < step; i += threads) {
      const float grad = dy[Dense ? start + i : sy.offset(i, c, height, width)];
      if (WriteInput || dw) {
        const float value = x[Dense ? start + i : sx.offset(i, c, height, width)];
        total.x += grad * ((value - mean[c * sm]) * scale);
      }
      total.y += grad;
    }
  }
  sums[t] = total;
  __syncthreads();
  for (int step = threads / 2; step; step /= 2) {
    if (t < step) {
      sums[t].x += sums[t + step].x;
      sums[t].y += sums[t + step].y;
    }
    __syncthreads();
  }
  if (!t) {
    if (dw) dw[c * sw] = sums[0].x;
    if (db) db[c * sb] = sums[0].y;
  }
  if constexpr (WriteInput) {
    const float gamma = weight ? weight[c * sg] : 1.0f;
    const float avg = sums[0].y / count;
    const float correction = sums[0].x / count;
    for (std::size_t base = 0, start = c * plane; base < count; base += step, start += batch_stride) {
      for (std::size_t i = t; i < step; i += threads) {
        const float value = x[Dense ? start + i : sx.offset(i, c, height, width)];
        const float xhat = (value - mean[c * sm]) * scale;
        const float centered = dy[Dense ? start + i : sy.offset(i, c, height, width)] - avg;
        dx[Dense ? start + i : sd.offset(i, c, height, width)] = (centered - xhat * correction) * scale * gamma;
      }
    }
  }
}

template<bool Dense, bool WriteInput, class Stream>
void submit(Stream stream, const BackwardArgs &a) {
  auto ptr = [](const std::optional<Tensor> &x) {
    return x ? static_cast<float *>(const_cast<void *>(x->data())) : nullptr;
  };
  const auto channels = a.input.size(1);
  reduce_channels<Dense, WriteInput><<<channels, threads, 0, stream>>>(
      static_cast<const float *>(a.input.data()), Nchw(a.input),
      static_cast<const float *>(a.grad_out.data()), Nchw(a.grad_out),
      a.input.size(2), a.input.size(3), a.input.numel() / channels, a.input.numel() / a.input.size(0),
      static_cast<const float *>(a.saved_mean.data()), a.saved_mean.stride(0),
      static_cast<const float *>(a.saved_invstd.data()), a.saved_invstd.stride(0),
      ptr(a.weight), a.weight ? a.weight->stride(0) : 0,
      ptr(a.grad_input), Nchw(a.grad_input ? *a.grad_input : a.input),
      ptr(a.grad_weight), a.grad_weight ? a.grad_weight->stride(0) : 0,
      ptr(a.grad_bias), a.grad_bias ? a.grad_bias->stride(0) : 0);
}

template<bool WriteInput, class Stream>
void launch(Stream stream, const BackwardArgs &a) {
  if ((a.input.size(2) * a.input.size(3)) % threads == 0 &&
      a.input.IsContiguous() && a.grad_out.IsContiguous() &&
      (!WriteInput || a.grad_input->IsContiguous()))
    submit<true, WriteInput>(stream, a);
  else
    submit<false, WriteInput>(stream, a);
}
} // namespace
} // namespace infini::ops::cuda_style::batch_norm
