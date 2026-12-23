// Parameter gradients need only channel reductions. Keep cuDNN for dense
// tensors and address arbitrary valid strides here without staged NCHW copies.
#include <infini/ops/contracts/batch_norm_backward_v2.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace infini::ops::nvidia {
namespace {
struct Nchw {
  const float *data;
  std::size_t n, c, h, w;
  explicit Nchw(const Tensor &x)
      : data(static_cast<const float *>(x.data())), n(x.stride(0)), c(x.stride(1)),
        h(x.stride(2)), w(x.stride(3)) {}
  __device__ float at(std::size_t i, int channel, int height, int width) const {
    return data[(i / width / height) * n + channel * c + (i / width % height) * h + (i % width) * w];
  }
};

constexpr int threads = 256;
__global__ void reduce_channels(Nchw x, Nchw dy, int height, int width, int count,
                                const float *mean, std::size_t sm, const float *inv, std::size_t si,
                                float *dw, std::size_t sw, float *db, std::size_t sb) {
  __shared__ float2 sums[threads];
  const int c = blockIdx.x, t = threadIdx.x;
  float2 total = {0, 0};
  for (std::size_t i = t; i < count; i += threads) {
    const float grad = dy.at(i, c, height, width);
    if (dw) total.x += grad * (x.at(i, c, height, width) - mean[c * sm]);
    total.y += grad;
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
    if (dw) dw[c * sw] = sums[0].x * inv[c * si];
    if (db) db[c * sb] = sums[0].y;
  }
}
} // namespace

void parameter_gradients(const Context &context, const contracts::BatchNormBackwardV2::Args &a) {
  if (!a.grad_weight && !a.grad_bias) return;
  auto ptr = [](const std::optional<Tensor> &x) {
    return x ? static_cast<float *>(const_cast<void *>(x->data())) : nullptr;
  };
  const auto channels = a.input.size(1);
  reduce_channels<<<channels, threads, 0, static_cast<cudaStream_t>(context.stream)>>>(
      Nchw(a.input), Nchw(a.grad_out), a.input.size(2), a.input.size(3), a.input.numel() / channels,
      static_cast<const float *>(a.saved_mean.data()), a.saved_mean.stride(0),
      static_cast<const float *>(a.saved_invstd.data()), a.saved_invstd.stride(0),
      ptr(a.grad_weight), a.grad_weight ? a.grad_weight->stride(0) : 0,
      ptr(a.grad_bias), a.grad_bias ? a.grad_bias->stride(0) : 0);
  if (const auto error = cudaPeekAtLastError(); error != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace infini::ops::nvidia
