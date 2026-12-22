#include <musa_runtime.h>

#include <cstddef>
#include <cstdint>

#include "native/cuda/moore/ops/causal_conv1d_silu/kernel.h"

namespace {

__device__ __forceinline__ float activated(float x0, float x1, float x2,
                                           float x3, float w0, float w1,
                                           float w2, float w3, float bias) {
  float y = fmaf(x0, w0, bias);
  y = fmaf(x1, w1, y);
  y = fmaf(x2, w2, y);
  y = fmaf(x3, w3, y);
  return y * __frcp_rn(1.0f + __expf(-y));
}

__global__ void Metric5TunedDecodeConvSilu(const float* x, const float* weight,
                                           const float* bias, float* state,
                                           float* out, unsigned channels) {
  const unsigned channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (channel >= channels) return;
  const auto i = static_cast<size_t>(blockIdx.y) * channels + channel;
  const float* w = weight + channel * 4;
  float* history = state + i * 3;
  const float h0 = history[0], h1 = history[1], h2 = history[2], input = x[i];
  out[i] = activated(h0, h1, h2, input, w[0], w[1], w[2], w[3],
                     bias ? bias[channel] : 0.f);
  history[0] = h1;
  history[1] = h2;
  history[2] = input;
}

template <unsigned Tile>
__global__ void Metric5TunedPrefillConvSilu(const float* x, const float* weight,
                                            const float* bias, float* state,
                                            float* out, unsigned length,
                                            unsigned channels) {
  const unsigned channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (channel >= channels) return;
  const unsigned start = blockIdx.y * Tile;
  const auto batch = static_cast<size_t>(blockIdx.z);
  const float* input = x + batch * length * channels + channel;
  float* output = out + batch * length * channels + channel;
  float* history = state + (batch * channels + channel) * 3;
  const float* w = weight + channel * 4;
  const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
  const float intercept = bias ? bias[channel] : 0.f;
  // Only the first tile reads the incoming state. That same thread owns its
  // write.
  float h0 = start ? input[(start - 3) * channels] : history[0];
  float h1 = start ? input[(start - 2) * channels] : history[1];
  float h2 = start ? input[(start - 1) * channels] : history[2];
#pragma unroll
  for (unsigned offset = 0; offset < Tile; ++offset) {
    const unsigned token = start + offset;
    if (token < length) {
      const float sample = input[token * channels];
      output[token * channels] =
          activated(h0, h1, h2, sample, w0, w1, w2, w3, intercept);
      h0 = h1;
      h1 = h2;
      h2 = sample;
    }
  }
  if (start == 0) {
    if (length > Tile) {
      h0 = input[(length - 3) * channels];
      h1 = input[(length - 2) * channels];
      h2 = input[(length - 1) * channels];
    }
    history[0] = h0;
    history[1] = h1;
    history[2] = h2;
  }
}
}  // namespace

namespace infini::ops {
namespace {
bool Overlaps(const Tensor a, const Tensor b) {
  const auto first = reinterpret_cast<std::uintptr_t>(a.data());
  const auto second = reinterpret_cast<std::uintptr_t>(b.data());
  return first <= second ? second - first < a.numel() * sizeof(float)
                         : first - second < b.numel() * sizeof(float);
}
}  // namespace

using FusedConv = Operator<CausalConv1dSilu, Device::Type::kMoore>;

bool FusedConv::supports(const Tensor x, const Tensor weight,
                         const std::optional<Tensor> bias, Tensor state,
                         Tensor out) {
  const auto valid = [&](const Tensor tensor) {
    return tensor.device() == x.device() &&
           tensor.dtype() == DataType::kFloat32 && tensor.IsContiguous() &&
           tensor.data() != nullptr;
  };
  if (x.device().type() != Device::Type::kMoore || !valid(x) ||
      !valid(weight) || !valid(state) || !valid(out) || x.ndim() != 3)
    return false;
  const auto batch = x.size(0), length = x.size(1), channels = x.size(2);
  if (batch == 0 || batch > 16 || length == 0 || length > 4096 ||
      channels == 0 || channels > 4096 || out.shape() != x.shape() ||
      weight.shape() != Tensor::Shape{channels, 1, 4} || state.ndim() != 3 ||
      state.size(0) < batch || state.size(1) != channels ||
      state.size(2) != 3 ||
      (bias && (!valid(*bias) || bias->shape() != Tensor::Shape{channels})))
    return false;
  for (const auto input : {x, weight, state})
    if (Overlaps(out, input)) return false;
  return !Overlaps(state, x) && !Overlaps(state, weight) &&
         (!bias || (!Overlaps(out, *bias) && !Overlaps(state, *bias)));
}

void FusedConv::operator()(const Tensor x, const Tensor weight,
                           const std::optional<Tensor> bias, Tensor state,
                           Tensor out) const {
  if (!supports(x, weight, bias, state, out))
    throw std::invalid_argument(
        "Unsupported causal convolution and SiLU metadata.");
  const unsigned batch = x.size(0), length = x.size(1), channels = x.size(2);
  const auto stream = static_cast<musaStream_t>(stream_);
  const auto* input = static_cast<const float*>(x.data());
  const auto* weights = static_cast<const float*>(weight.data());
  const auto* intercept =
      bias ? static_cast<const float*>(bias->data()) : nullptr;
  auto* history = static_cast<float*>(state.data());
  auto* output = static_cast<float*>(out.data());
  if (length == 1) {
    Metric5TunedDecodeConvSilu<<<dim3((channels + 63) / 64, batch), 64, 0,
                                 stream>>>(input, weights, intercept, history,
                                           output, channels);
  } else if (length >= 4096) {
    Metric5TunedPrefillConvSilu<32>
        <<<dim3((channels + 127) / 128, (length + 31) / 32, batch), 128, 0,
           stream>>>(input, weights, intercept, history, output, length,
                     channels);
  } else {
    Metric5TunedPrefillConvSilu<8>
        <<<dim3((channels + 127) / 128, (length + 7) / 8, batch), 128, 0,
           stream>>>(input, weights, intercept, history, output, length,
                     channels);
  }
  if (musaGetLastError() != musaSuccess)
    throw std::runtime_error("Causal convolution and SiLU launch failed.");
}
}  // namespace infini::ops
