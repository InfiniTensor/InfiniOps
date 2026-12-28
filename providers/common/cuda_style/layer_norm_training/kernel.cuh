#pragma once

#include <infini/ops/contracts/layer_norm_training.h>
#include <infini/ops/contracts/layer_norm_backward.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

namespace infini::ops::cuda_style::layer_norm_training {

// Each block owns one row, independent of the native warp or wave width.
template <class T, int Threads>
__global__ void row_welford(const T *x, const T *weight, const T *bias, T *out,
                            float *mean, float *rstd, int rows, int width, float eps) {
  static_assert(Threads > 0 && !(Threads & (Threads - 1)));
  struct Moments { int count; float avg, m2; };
  __shared__ Moments partial[Threads];
  const int lane = threadIdx.x;
  for (std::int64_t row = blockIdx.x; row < rows; row += gridDim.x) {
    const auto start = row * width;
    Moments local{};
    for (std::int64_t col = lane; col < width; col += Threads) {
      const float value = static_cast<float>(x[start + col]);
      const float delta = value - local.avg;
      ++local.count;
      local.avg += delta / local.count;
      local.m2 += delta * (value - local.avg);
    }
    partial[lane] = local;
    __syncthreads();
    for (int step = Threads / 2; step; step /= 2) {
      if (lane < step) {
        auto &a = partial[lane];
        const auto b = partial[lane + step];
        if (b.count) {
          if (!a.count) {
            a = b;
          } else {
            const float delta = b.avg - a.avg;
            const float ratio = float(b.count) / (a.count + b.count);
            a.m2 += b.m2 + delta * delta * (a.count * ratio);
            a.avg += delta * ratio;
            a.count += b.count;
          }
        }
      }
      __syncthreads();
    }
    const auto stats = partial[0];
    const float inv = rsqrtf(stats.m2 / width + eps);
    if (!lane) {
      mean[row] = stats.avg;
      rstd[row] = inv;
    }
    for (std::int64_t col = lane; col < width; col += Threads) {
      float value = (static_cast<float>(x[start + col]) - stats.avg) * inv;
      if (weight) value *= static_cast<float>(weight[col]);
      if (bias) value += static_cast<float>(bias[col]);
      out[start + col] = static_cast<T>(value);
    }
    __syncthreads();
  }
}

template <class T>
__global__ void forward_kernel(const T *x, const T *weight, const T *bias, T *out,
                               float *mean, float *rstd, int rows, int width, float eps) {
  for (std::int64_t row = blockIdx.x * blockDim.x + threadIdx.x; row < rows; row += blockDim.x * gridDim.x) {
    float sum = 0.0f;
    for (int col = 0; col < width; ++col) sum += static_cast<float>(x[row * width + col]);
    const float avg = sum / width;
    float variance = 0.0f;
    for (int col = 0; col < width; ++col) {
      const float delta = static_cast<float>(x[row * width + col]) - avg;
      variance += delta * delta;
    }
    const float inv = rsqrtf(variance / width + eps);
    mean[row] = avg;
    rstd[row] = inv;
    for (int col = 0; col < width; ++col) {
      float value = (static_cast<float>(x[row * width + col]) - avg) * inv;
      if (weight) value *= static_cast<float>(weight[col]);
      if (bias) value += static_cast<float>(bias[col]);
      out[row * width + col] = static_cast<T>(value);
    }
  }
}

// Preserve the original column-by-column FP32 addition order. Coalesce both
// reads and the output write, including the second pass over the row.
template <class T>
__global__ void ordered_dx(const T *dy, const T *x, const T *weight,
                           const float *mean, const float *rstd, T *dx, int width) {
  const int r = blockIdx.x, offset = r * width;
  const float avg = mean[r], inv = rstd[r];
  __shared__ float weighted[1024], centered[1024], sums[2];
  for (int c = threadIdx.x; c < width; c += blockDim.x) {
    float g = static_cast<float>(dy[offset+c]);
    if (weight) g *= static_cast<float>(weight[c]);
    weighted[c] = g;
    centered[c] = (static_cast<float>(x[offset+c]) - avg) * inv;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.0f, ns = 0.0f;
#pragma unroll 16
    for (int i = 0; i < width; ++i) {
      s += weighted[i];
      ns += weighted[i] * centered[i];
    }
    sums[0] = s;
    sums[1] = ns;
  }
  __syncthreads();
  for (int c = threadIdx.x; c < width; c += blockDim.x)
    dx[offset+c] = static_cast<T>(inv * (weighted[c] - (sums[0] + centered[c]*sums[1]) / width));
}

template <class T>
__global__ void input_grad_kernel(const T *dy, const T *x, const T *weight,
                                  const float *mean, const float *rstd, T *dx,
                                  int rows, int width) {
  for (std::int64_t row = blockIdx.x * blockDim.x + threadIdx.x; row < rows; row += blockDim.x * gridDim.x) {
    float sum = 0.0f, sum_normalized = 0.0f;
    const float avg = mean[row], inv = rstd[row];
    for (int col = 0; col < width; ++col) {
      float grad = static_cast<float>(dy[row * width + col]);
      if (weight) grad *= static_cast<float>(weight[col]);
      const float normalized = (static_cast<float>(x[row * width + col]) - avg) * inv;
      sum += grad;
      sum_normalized += grad * normalized;
    }
    for (int col = 0; col < width; ++col) {
      float grad = static_cast<float>(dy[row * width + col]);
      if (weight) grad *= static_cast<float>(weight[col]);
      const float normalized = (static_cast<float>(x[row * width + col]) - avg) * inv;
      dx[row * width + col] = static_cast<T>(inv * (grad - (sum + normalized * sum_normalized) / width));
    }
  }
}

template <class T>
__global__ void param_grad_kernel(const T *dy, const T *x, const float *mean,
                                  const float *rstd, T *dw, T *db, int rows, int width) {
  for (std::int64_t col = blockIdx.x * blockDim.x + threadIdx.x; col < width; col += blockDim.x * gridDim.x) {
    float weight_sum = 0.0f, bias_sum = 0.0f;
    for (int row = 0; row < rows; ++row) {
      const float grad = static_cast<float>(dy[row * width + col]);
      bias_sum += grad;
      weight_sum += grad * (static_cast<float>(x[row * width + col]) - mean[row]) * rstd[row];
    }
    if (dw) dw[col] = static_cast<T>(weight_sum);
    if (db) db[col] = static_cast<T>(bias_sum);
  }
}

template <class T> const T *read(const Tensor &t) { return static_cast<const T *>(t.data()); }
template <class T> T *write(const Tensor &t) { return static_cast<T *>(const_cast<void *>(t.data())); }
template <class T> const T *optional_read(const std::optional<Tensor> &t) { return t ? read<T>(*t) : nullptr; }
template <class T> T *optional_write(const std::optional<Tensor> &t) { return t ? write<T>(*t) : nullptr; }
inline int blocks(int n) { return std::min(65535, 1 + (n - 1) / 128); }
template <class Backend, class Args> Support supported(const Context &context, const Args &args) {
  if (args.input.numel() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return Support::No("Training LayerNorm exceeds int32 indexing");
  if (context.device.type() != Backend::device || !context.stream || !Backend::current(context))
    return Support::No("Training LayerNorm requires its owning device");
  return Support::Yes();
}

template <class T, class Backend, int Threads> void launch_forward(const Context &ctx, const contracts::LayerNormTraining::Args &a,
                                       const contracts::LayerNormTraining::Attrs &attrs) {
  int width = a.input.size(-1), rows = a.input.numel() / width;
  // A partial block is valid. Empty lanes never enter the reduction.
  if constexpr (Threads > 0) {
    if (width >= Threads / 4 && rows) {
      const auto stream = static_cast<typename Backend::Stream>(ctx.stream);
      row_welford<T, Threads><<<std::min(rows, 65535), Threads, 0, stream>>>(
          read<T>(a.input), optional_read<T>(a.weight), optional_read<T>(a.bias), write<T>(a.out),
          write<float>(a.mean), write<float>(a.rstd), rows, width, static_cast<float>(attrs.eps));
      Backend::check_launch();
      return;
    }
  }
  forward_kernel<T><<<blocks(rows), 128, 0, static_cast<typename Backend::Stream>(ctx.stream)>>>(
      read<T>(a.input), optional_read<T>(a.weight), optional_read<T>(a.bias), write<T>(a.out),
      write<float>(a.mean), write<float>(a.rstd), rows, width, static_cast<float>(attrs.eps));
  Backend::check_launch();
}
template <class T, class Backend> void launch_backward(const Context &ctx, const contracts::LayerNormBackward::Args &a) {
  int width = a.input.size(-1), rows = a.input.numel() / width;
  auto stream = static_cast<typename Backend::Stream>(ctx.stream);
  if (a.grad_input) {
    if (Backend::device == Device::Type::kNvidia && width >= 256 && width <= 1024 && rows >= 256) {
      ordered_dx<T><<<rows, 128, 0, stream>>>(read<T>(a.grad_out), read<T>(a.input),
          optional_read<T>(a.weight), read<float>(a.mean), read<float>(a.rstd), write<T>(*a.grad_input), width);
    } else {
      input_grad_kernel<T><<<blocks(rows), 128, 0, stream>>>(read<T>(a.grad_out), read<T>(a.input),
        optional_read<T>(a.weight), read<float>(a.mean), read<float>(a.rstd), write<T>(*a.grad_input), rows, width);
    }
    Backend::check_launch();
  }
  if (a.grad_weight || a.grad_bias) {
    const int threads = (Backend::device == Device::Type::kNvidia && width >= 256 && width <= 4096) ? 32 : 128;
    param_grad_kernel<T><<<std::min(65535, 1+(width-1)/threads), threads, 0, stream>>>(read<T>(a.grad_out), read<T>(a.input),
        read<float>(a.mean), read<float>(a.rstd), optional_write<T>(a.grad_weight), optional_write<T>(a.grad_bias), rows, width);
    Backend::check_launch();
  }
}

template <class Backend, int Threads>
class Forward final : public sdk::Implementation<contracts::LayerNormTraining> {
  void execute(const Context &ctx, const contracts::LayerNormTraining::Args &a,
               const contracts::LayerNormTraining::Attrs &attrs) override {
    switch (a.input.dtype()) {
      case DataType::kFloat32: launch_forward<float, Backend, Threads>(ctx, a, attrs); break;
      case DataType::kFloat16: launch_forward<__half, Backend, Threads>(ctx, a, attrs); break;
      case DataType::kBFloat16: launch_forward<typename Backend::BFloat16, Backend, Threads>(ctx, a, attrs); break;
      default: throw std::invalid_argument("unsupported LayerNormTraining dtype");
    }
  }
};
template <class Backend>
class Backward final : public sdk::Implementation<contracts::LayerNormBackward> {
  void execute(const Context &ctx, const contracts::LayerNormBackward::Args &a,
               const contracts::LayerNormBackward::Attrs &) override {
    switch (a.input.dtype()) {
      case DataType::kFloat32: launch_backward<float, Backend>(ctx, a); break;
      case DataType::kFloat16: launch_backward<__half, Backend>(ctx, a); break;
      case DataType::kBFloat16: launch_backward<typename Backend::BFloat16, Backend>(ctx, a); break;
      default: throw std::invalid_argument("unsupported LayerNormBackward dtype");
    }
  }
};
template <class Backend, int Threads = 0>
void add(sdk::Registry &registry, const std::string &prefix) {
  constexpr auto device = Backend::device;
  using F = contracts::LayerNormTraining;
  using B = contracts::LayerNormBackward;
  const std::string f = prefix + ".layer_norm_training:" + F::hash;
  const std::string b = prefix + ".layer_norm_backward:" + B::hash;
  registry.add<F>({f, F::hash, [](const Context &c, const F::Args &a, const F::Attrs &) { return supported<Backend>(c, a); },
                   [](const Context &, const F::Args &, const F::Attrs &) { return std::make_unique<Forward<Backend, Threads>>(); }, device});
  registry.add<B>({b, B::hash, [](const Context &c, const B::Args &a, const B::Attrs &) { return supported<Backend>(c, a); },
                   [](const Context &, const B::Args &, const B::Attrs &) { return std::make_unique<Backward<Backend>>(); }, device});
  registry.set_default<F>(device, f);
  registry.set_default<B>(device, b);
}
} // namespace infini::ops::cuda_style::layer_norm_training
