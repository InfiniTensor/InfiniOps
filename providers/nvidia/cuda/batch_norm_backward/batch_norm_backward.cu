#include <infini/ops/contracts/batch_norm_backward.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::BatchNormBackward;
constexpr auto device = Device::Type::kNvidia;
constexpr int threads = 256;
constexpr int warp_size = 32;
constexpr int samples_per_tile = threads * 4;

struct Partial {
  float dy;
  float dy_xhat;
};

__device__ Partial warp_sum(Partial value) {
  for (int offset = warp_size / 2; offset; offset /= 2) {
    value.dy += __shfl_down_sync(0xffffffffu, value.dy, offset);
    value.dy_xhat += __shfl_down_sync(0xffffffffu, value.dy_xhat, offset);
  }
  return value;
}

__device__ Partial block_sum(Partial value) {
  __shared__ Partial warps[threads / warp_size];
  value = warp_sum(value);
  const int lane = threadIdx.x % warp_size;
  const int warp = threadIdx.x / warp_size;
  if (lane == 0) warps[warp] = value;
  __syncthreads();
  if (warp == 0) {
    value = lane < threads / warp_size ? warps[lane] : Partial{};
    value = warp_sum(value);
  }
  return value;
}

__global__ void reduce_tiles(const float *input, const float *grad_out, const float *mean,
                             const float *invstd, Partial *partials, int channels,
                             int spatial, int samples, int tiles, bool need_xhat) {
  const int channel = blockIdx.x / tiles;
  const auto start = static_cast<std::int64_t>(blockIdx.x % tiles) * samples_per_tile;
  const auto end = start + samples_per_tile;
  const float mu = need_xhat ? mean[channel] : 0.0f;
  const float scale = need_xhat ? invstd[channel] : 0.0f;
  Partial sum{};
  for (auto sample = start + threadIdx.x; sample < samples && sample < end; sample += threads) {
    const int row = static_cast<int>(sample);
    const int index = ((row / spatial) * channels + channel) * spatial + row % spatial;
    const float dy = grad_out[index];
    sum.dy += dy;
    if (need_xhat) sum.dy_xhat += dy * ((input[index] - mu) * scale);
  }
  sum = block_sum(sum);
  if (threadIdx.x == 0) partials[blockIdx.x] = sum;
}

__global__ void reduce_channels(Partial *partials, float *grad_weight, float *grad_bias,
                               int tiles, bool need_input) {
  const int channel = blockIdx.x;
  auto *channel_partials = partials + channel * tiles;
  Partial sum{};
  for (int tile = threadIdx.x; tile < tiles; tile += threads) {
    sum.dy += channel_partials[tile].dy;
    sum.dy_xhat += channel_partials[tile].dy_xhat;
  }
  sum = block_sum(sum);
  if (threadIdx.x == 0) {
    if (grad_weight) grad_weight[channel] = sum.dy_xhat;
    if (grad_bias) grad_bias[channel] = sum.dy;
    // block_sum has synchronized all readers of the partials.
    if (need_input) channel_partials[0] = sum;
  }
}

__global__ void write_input_gradient(const float *input, const float *grad_out,
                                     const float *mean, const float *invstd,
                                     const float *weight, const Partial *sums,
                                     float *grad_input, int elements, int channels,
                                     int spatial, int tiles, float reciprocal_samples) {
  const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= static_cast<unsigned>(elements)) return;
  const int channel = (index / spatial) % channels;
  const Partial sum = sums[channel * tiles];
  const float scale = invstd[channel];
  const float xhat = (input[index] - mean[channel]) * scale;
  const float centered = grad_out[index] - sum.dy * reciprocal_samples;
  const float gamma = weight ? weight[channel] : 1.0f;
  grad_input[index] = (centered - xhat * (sum.dy_xhat * reciprocal_samples)) * scale * gamma;
}

bool owning_stream(const Context &context) {
  CUcontext current{}, stream_context{};
  CUdevice ordinal{};
  return context.device.type() == device && context.stream &&
         cuCtxGetCurrent(&current) == CUDA_SUCCESS && current &&
         cuCtxGetDevice(&ordinal) == CUDA_SUCCESS && ordinal >= 0 &&
         static_cast<std::size_t>(ordinal) == context.device.index() &&
         cuStreamGetCtx(static_cast<CUstream>(context.stream), &stream_context) == CUDA_SUCCESS &&
         stream_context == current;
}

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  // Rank, matching dtypes/shapes/devices, and aliasing are checked by the contract.
  for (const auto *tensor : {&args.input, &args.grad_out, &args.saved_mean, &args.saved_invstd,
                             args.weight ? &*args.weight : nullptr,
                             args.grad_input ? &*args.grad_input : nullptr,
                             args.grad_weight ? &*args.grad_weight : nullptr,
                             args.grad_bias ? &*args.grad_bias : nullptr}) {
    if (tensor && !tensor->IsContiguous())
      return Support::No("NVIDIA BatchNormBackward requires contiguous FP32 tensors");
  }
  constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  std::size_t elements = 1;
  for (auto dimension : args.input.shape()) {
    if (!dimension || dimension > limit / elements)
      return Support::No("NVIDIA BatchNormBackward dimensions exceed int32 indexing");
    elements *= dimension;
  }
  if (!owning_stream(context))
    return Support::No("NVIDIA BatchNormBackward requires an explicit stream in the active CUDA context");
  return Support::Yes();
}

void check_launch(const char *operation) {
  const auto status = cudaGetLastError();
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

class BatchNormBackwardPlan final : public sdk::Implementation<Contract> {
 public:
  explicit BatchNormBackwardPlan(const Contract::Args &args)
      : elements_(static_cast<int>(args.input.numel())),
        channels_(static_cast<int>(args.input.size(1))),
        spatial_(static_cast<int>(args.input.size(2) * args.input.size(3))),
        samples_(elements_ / channels_),
        tiles_(1 + (samples_ - 1) / samples_per_tile),
        writes_(args.grad_input || args.grad_weight || args.grad_bias) {}

  std::size_t workspace_size_in_bytes() const override {
    return writes_ ? sizeof(Partial) * static_cast<std::size_t>(channels_) * tiles_ : 0;
  }

  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!writes_) return;
    if (reinterpret_cast<std::uintptr_t>(context.workspace) % alignof(Partial))
      throw std::invalid_argument("NVIDIA BatchNormBackward workspace is misaligned");
    auto *partials = static_cast<Partial *>(context.workspace);
    const auto stream = static_cast<cudaStream_t>(context.stream);
    const auto *input = static_cast<const float *>(args.input.data());
    const auto *grad_out = static_cast<const float *>(args.grad_out.data());
    const auto *mean = static_cast<const float *>(args.saved_mean.data());
    const auto *invstd = static_cast<const float *>(args.saved_invstd.data());
    const auto output = [](const auto &tensor) {
      return tensor ? static_cast<float *>(const_cast<void *>(tensor->data())) : nullptr;
    };
    const bool need_input = args.grad_input.has_value();
    reduce_tiles<<<channels_ * tiles_, threads, 0, stream>>>(
        input, grad_out, mean, invstd, partials, channels_, spatial_, samples_, tiles_,
        need_input || args.grad_weight.has_value());
    check_launch("submit NVIDIA BatchNormBackward tile reduction");
    reduce_channels<<<channels_, threads, 0, stream>>>(
        partials, output(args.grad_weight), output(args.grad_bias), tiles_, need_input);
    check_launch("submit NVIDIA BatchNormBackward channel reduction");
    if (need_input) {
      const auto *weight = args.weight ? static_cast<const float *>(args.weight->data()) : nullptr;
      write_input_gradient<<<1 + (elements_ - 1) / threads, threads, 0, stream>>>(
          input, grad_out, mean, invstd, weight, partials, output(args.grad_input),
          elements_, channels_, spatial_, tiles_, 1.0f / samples_);
      check_launch("submit NVIDIA BatchNormBackward input gradient");
    }
  }

 private:
  int elements_, channels_, spatial_, samples_, tiles_;
  bool writes_;
};

struct nvidia_cuda_batch_norm_backward final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_batch_norm_backward::publish(sdk::Registry &registry) {
  const std::string id = "nvidia.cuda.batch_norm_backward";
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<BatchNormBackwardPlan>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_batch_norm_backward)
