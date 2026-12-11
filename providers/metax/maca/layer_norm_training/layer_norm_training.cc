#include <infini/ops/contracts/layer_norm_training.h>
#include <infini/ops/contracts/layer_norm_backward.h>
#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>
#include <mcr/mc_runtime.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;

template <class T>
__global__ void forward_kernel(const T *x, const T *weight, const T *bias, T *out,
                               float *mean, float *rstd, int rows, int width, float eps) {
  for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < rows; row += blockDim.x * gridDim.x) {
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

template <class T>
__global__ void input_grad_kernel(const T *dy, const T *x, const T *weight,
                                  const float *mean, const float *rstd, T *dx,
                                  int rows, int width) {
  for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < rows; row += blockDim.x * gridDim.x) {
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
  for (int col = blockIdx.x * blockDim.x + threadIdx.x; col < width; col += blockDim.x * gridDim.x) {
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
int blocks(int n) { return std::min(65535, 1 + (n - 1) / 128); }
void check_launch() { auto status = mcPeekAtLastError(); if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status)); }

template <class Args> Support supported(const Context &context, const Args &args) {
  if (args.input.numel() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return Support::No("MetaX training LayerNorm exceeds int32 indexing");
  int current = -1;
  if (mcGetDevice(&current) != mcSuccess || current != context.device.index())
    return Support::No("MetaX training LayerNorm requires its owning device");
  return Support::Yes();
}

template <class T> void launch_forward(const Context &ctx, const contracts::LayerNormTraining::Args &a,
                                       const contracts::LayerNormTraining::Attrs &attrs) {
  int width = a.input.size(-1), rows = a.input.numel() / width;
  forward_kernel<T><<<blocks(rows), 128, 0, static_cast<mcStream_t>(ctx.stream)>>>(
      read<T>(a.input), optional_read<T>(a.weight), optional_read<T>(a.bias), write<T>(a.out),
      write<float>(a.mean), write<float>(a.rstd), rows, width, static_cast<float>(attrs.eps));
  check_launch();
}
template <class T> void launch_backward(const Context &ctx, const contracts::LayerNormBackward::Args &a) {
  int width = a.input.size(-1), rows = a.input.numel() / width;
  auto stream = static_cast<mcStream_t>(ctx.stream);
  if (a.grad_input) {
    input_grad_kernel<T><<<blocks(rows), 128, 0, stream>>>(read<T>(a.grad_out), read<T>(a.input),
        optional_read<T>(a.weight), read<float>(a.mean), read<float>(a.rstd), write<T>(*a.grad_input), rows, width);
    check_launch();
  }
  if (a.grad_weight || a.grad_bias) {
    param_grad_kernel<T><<<blocks(width), 128, 0, stream>>>(read<T>(a.grad_out), read<T>(a.input),
        read<float>(a.mean), read<float>(a.rstd), optional_write<T>(a.grad_weight), optional_write<T>(a.grad_bias), rows, width);
    check_launch();
  }
}

class Forward final : public sdk::Kernel<contracts::LayerNormTraining> {
  void execute(const Context &ctx, const contracts::LayerNormTraining::Args &a,
               const contracts::LayerNormTraining::Attrs &attrs) override {
    switch (a.input.dtype()) {
      case DataType::kFloat32: launch_forward<float>(ctx, a, attrs); break;
      case DataType::kFloat16: launch_forward<__half>(ctx, a, attrs); break;
      case DataType::kBFloat16: launch_forward<__maca_bfloat16>(ctx, a, attrs); break;
      default: throw std::invalid_argument("unsupported LayerNormTraining dtype");
    }
  }
};
class Backward final : public sdk::Kernel<contracts::LayerNormBackward> {
  void execute(const Context &ctx, const contracts::LayerNormBackward::Args &a,
               const contracts::LayerNormBackward::Attrs &) override {
    switch (a.input.dtype()) {
      case DataType::kFloat32: launch_backward<float>(ctx, a); break;
      case DataType::kFloat16: launch_backward<__half>(ctx, a); break;
      case DataType::kBFloat16: launch_backward<__maca_bfloat16>(ctx, a); break;
      default: throw std::invalid_argument("unsupported LayerNormBackward dtype");
    }
  }
};
void register_layer_norm(sdk::Registry &registry) {
  using F = contracts::LayerNormTraining;
  using B = contracts::LayerNormBackward;
  const std::string f = std::string("metax.maca.layer_norm_training:") + F::hash;
  const std::string b = std::string("metax.maca.layer_norm_backward:") + B::hash;
  registry.add<F>({f, F::hash, [](const Context &c, const F::Args &a, const F::Attrs &) { return supported(c, a); },
                   [](const Context &, const F::Args &, const F::Attrs &) { return std::make_unique<Forward>(); }, device});
  registry.add<B>({b, B::hash, [](const Context &c, const B::Args &a, const B::Attrs &) { return supported(c, a); },
                   [](const Context &, const B::Args &, const B::Attrs &) { return std::make_unique<Backward>(); }, device});
  registry.set_default<F>(device, f);
  registry.set_default<B>(device, b);
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(metax_maca_layer_norm_training, register_layer_norm)
