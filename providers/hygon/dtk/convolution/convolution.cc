#include "kernel.h"

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/ops/convolution/kernel.cuh"
#include "submission.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

// Use the native stream query without mixing HIP and DTK CUDA headers.
extern "C" int hipStreamGetDevice(void *, int *);

namespace infini::ops::hygon {
namespace {
constexpr auto device = Device::Type::kHygon;
using Backend = Runtime<device>;
} // namespace

void submit_convolution(void *stream, const cuda_style::ConvolutionMetadata &views,
                        const ConvolutionLaunch &launch, const void *input,
                        const void *weight, const void *bias, void *out) {
  // DTK's RuntimeUtils caps the generic CUDA block policy at 256.
  const auto threads = RuntimeUtils<device>::GetOptimalBlockSize();
  const auto width = std::min(static_cast<std::size_t>(threads), launch.outputs);
  const auto grid = static_cast<unsigned>((launch.outputs - 1) / width + 1);
  const auto cuda_stream = static_cast<Backend::Stream>(stream);
  using Storage = ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;
  DispatchFunc<Storage, List<128, 256>>(
      {static_cast<std::int64_t>(launch.dtype), threads},
      [&](auto tag) {
        using T = TypeMapType<device, ListGet<0>(tag)>;
        ConvKernel<device, T, ListGet<1>(tag)><<<grid, static_cast<unsigned>(width), 0, cuda_stream>>>(
            static_cast<T *>(out), static_cast<const T *>(input), static_cast<const T *>(weight),
            static_cast<const T *>(bias), views.input_shape, views.weight_shape, views.out_shape,
            views.input_strides, views.weight_strides, views.out_strides, views.bias_stride,
            views.padding, views.stride, views.dilation, launch.outputs, launch.dimensions,
            launch.kernel_elements, launch.groups, launch.has_bias);
      },
      "CudaConv::operator()");
}

namespace {
using Contract = contracts::Convolution;

// One block covers eight rows and four output channels. Adjacent lanes
// read adjacent pixels and share uniform filter addresses. Each accumulator
// follows ConvKernel's channel, kernel-row, kernel-column order.
constexpr int channel_tile = 4;
constexpr int row_threads = 256;

__global__ void ordered_3x3(const float *input, const float *weight, float *out) {
  constexpr int plane = 32 * 32;
  constexpr int channels = 64;
  const int pixel = (blockIdx.x % (plane / row_threads)) * row_threads + threadIdx.x;
  const int group = blockIdx.x / (plane / row_threads);
  const int batch = group / (channels / channel_tile);
  const int first = group % (channels / channel_tile) * channel_tile;
  const int row = pixel / 32;
  const int col = pixel % 32;
  float sums[channel_tile] = {};
  for (int c = 0; c < channels; ++c) {
#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
      const int y = row + ky - 1;
      if (static_cast<unsigned>(y) >= 32)
        continue;
#pragma unroll
      for (int kx = 0; kx < 3; ++kx) {
        const int x = col + kx - 1;
        // Skip padding, including when its weight is non-finite.
        if (static_cast<unsigned>(x) >= 32)
          continue;
        const float value = input[(batch * channels + c) * plane + y * 32 + x];
#pragma unroll
        for (int i = 0; i < channel_tile; ++i) {
          const int tap = ((first + i) * channels + c) * 9 + ky * 3 + kx;
          sums[i] = fmaf(value, weight[tap], sums[i]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < channel_tile; ++i)
    out[(batch * channels + first + i) * plane + pixel] = sums[i];
}

bool use_ordered_3x3(const Contract::Args &a, const Contract::Attrs &attrs) {
  return a.input.dtype() == DataType::kFloat32 && !a.bias && attrs.groups == 1 &&
         a.input.ndim() == 4 && a.input.size(0) == 32 && a.input.size(1) == 64 &&
         a.input.size(2) == 32 && a.input.size(3) == 32 && a.weight.size(0) == 64 &&
         a.weight.size(2) == 3 && a.weight.size(3) == 3 &&
         attrs.stride[0] == 1 && attrs.stride[1] == 1 &&
         attrs.padding[0] == 1 && attrs.padding[1] == 1 &&
         attrs.dilation[0] == 1 && attrs.dilation[1] == 1 &&
         a.input.IsContiguous() && a.weight.IsContiguous() && a.out.IsContiguous() &&
         RuntimeUtils<device>::GetOptimalBlockSize() >= row_threads;
}

class Ordered3x3Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const Contract::Args &a,
               const Contract::Attrs &) override {
    const auto blocks = static_cast<unsigned>(a.out.numel() / (row_threads * channel_tile));
    ordered_3x3<<<blocks, row_threads, 0, static_cast<Backend::Stream>(context.stream)>>>(
        static_cast<const float *>(a.input.data()), static_cast<const float *>(a.weight.data()),
        static_cast<float *>(const_cast<void *>(a.out.data())));
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("Hygon 3x3 convolution launch: ") + cudaGetErrorString(status));
  }
};

// A block computes 64 output channels by 64 flattened patches. Each lane
// retains its 4x4 outputs for the full reduction in the pinned kernel's order.
constexpr int tile = 64;
constexpr int patch = 14;
constexpr int lane_width = 16;
constexpr int lanes = lane_width * lane_width;
constexpr int outputs_per_axis = tile / lane_width;

template <class T>
__global__ void patch_convolution(const T *input, const T *weight, const T *bias,
                                  T *out, int width) {
  // Use the pinned storage conversions only at the edges of the FP32 reduction.
  using Convert = Caster<device>;
  const int patches = width * width;
  const int first_patch = blockIdx.x % (patches / tile) * tile;
  const int first_channel = blockIdx.x / (patches / tile) * tile;
  const int lane = threadIdx.x;
  const int x = lane % lane_width;
  const int y = lane / lane_width;
  float acc[outputs_per_axis][outputs_per_axis];
#pragma unroll
  for (int i = 0; i < outputs_per_axis; ++i) {
    const float initial =
        bias ? Convert::Cast<float>(bias[first_channel + y + lane_width * i]) : 0.f;
#pragma unroll
    for (int j = 0; j < outputs_per_axis; ++j)
      acc[i][j] = initial;
  }

  // Stage one kernel row at a time. Odd pitches separate the banks used
  // by adjacent patches and channels during the shared-memory reads.
  __shared__ float pixels[tile][patch + 1];
  __shared__ float filters[tile][patch + 1];
  const int side = width * patch;
  for (int row = 0; row < 3 * patch; ++row) {
    const int offset = (row / patch * side + row % patch) * side;
#pragma unroll
    for (int k = lane; k < tile * patch; k += lanes) {
      const int item = k / patch;
      const int col = k % patch;
      const int p = first_patch + item;
      const int origin = (p / width * side + p % width) * patch;
      pixels[item][col] = Convert::Cast<float>(input[offset + origin + col]);
      filters[item][col] = Convert::Cast<float>(
          weight[((first_channel + item) * (3 * patch) + row) * patch + col]);
    }
    __syncthreads();
#pragma unroll
    for (int col = 0; col < patch; ++col) {
#pragma unroll
      for (int i = 0; i < outputs_per_axis; ++i) {
#pragma unroll
        for (int j = 0; j < outputs_per_axis; ++j)
          acc[i][j] = fmaf(pixels[x + lane_width * j][col],
                           filters[y + lane_width * i][col], acc[i][j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < outputs_per_axis; ++i) {
#pragma unroll
    for (int j = 0; j < outputs_per_axis; ++j)
      out[(first_channel + y + lane_width * i) * patches + first_patch + x + lane_width * j] =
          Convert::Cast<T>(acc[i][j]);
  }
}

bool use_patch_convolution(const Contract::Args &a, const Contract::Attrs &attrs) {
  if (a.input.ndim() != 4 || attrs.groups != 1 ||
      a.input.size(0) != 1 || a.input.size(1) != 3 ||
      a.weight.size(2) != patch || a.weight.size(3) != patch ||
      !a.input.IsContiguous() || !a.weight.IsContiguous() || !a.out.IsContiguous() ||
      (a.bias && !a.bias->IsContiguous()))
    return false;
  // The validated outputs have 24x24, 32x32 or 64x64 patches, all whole tiles.
  const auto side = a.input.size(2);
  const auto channels = a.weight.size(0);
  const bool common = (channels == 1024 && side == 448) || (channels == 1152 && side == 896);
  const bool fp32_only = channels == 1024 && (side == 336 || side == 896);
  const bool supported = (a.input.dtype() == DataType::kFloat32 && (common || fp32_only)) ||
                         (a.input.dtype() == DataType::kBFloat16 && common);
  return supported && a.input.size(3) == side &&
         attrs.stride[0] == patch && attrs.stride[1] == patch &&
         attrs.padding[0] == 0 && attrs.padding[1] == 0 &&
         attrs.dilation[0] == 1 && attrs.dilation[1] == 1 &&
         RuntimeUtils<device>::GetOptimalBlockSize() >= lanes;
}

template <class T>
class PatchConvolutionPlan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const Contract::Args &a,
               const Contract::Attrs &) override {
    const auto blocks = static_cast<unsigned>(a.out.numel() / (tile * tile));
    patch_convolution<T><<<blocks, lanes, 0, static_cast<Backend::Stream>(context.stream)>>>(
        static_cast<const T *>(a.input.data()), static_cast<const T *>(a.weight.data()),
        a.bias ? static_cast<const T *>(a.bias->data()) : nullptr,
        static_cast<T *>(const_cast<void *>(a.out.data())), static_cast<int>(a.out.size(3)));
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("Hygon patch convolution launch: ") + cudaGetErrorString(status));
  }
};

class ConvolutionPlan final : public sdk::Implementation<Contract> {
public:
  ConvolutionPlan(const Contract::Args &a, const Contract::Attrs &attrs)
      : outputs_(a.out.numel()), dimensions_(a.input.ndim() - 2), groups_(attrs.groups),
        dtype_(a.out.dtype()), has_bias_(a.bias.has_value()),
        views_(cuda_style::stage_convolution_metadata(
            a.input, a.weight, a.bias, a.out, attrs.stride, attrs.padding, attrs.dilation,
            [&](const std::byte *host, std::size_t bytes) {
              auto *data = metadata_.Allocate(bytes);
              if (Backend::Memcpy(data, host, bytes, Backend::kMemcpyHostToDevice) !=
                  Backend::kSuccess)
                throw std::runtime_error("CudaConv failed to upload device metadata");
              return data;
            })) {
    for (std::size_t d = 0; d < dimensions_; ++d)
      kernel_elements_ *= a.weight.size(d + 2);
  }

  void execute(const Context &context, const Contract::Args &a,
               const Contract::Attrs &) override {
    if (!outputs_)
      return;
    submit_convolution(context.stream, views_,
                       {outputs_, dimensions_, kernel_elements_, groups_, dtype_, has_bias_},
                       a.input.data(), a.weight.data(), a.bias ? a.bias->data() : nullptr,
                       const_cast<void *>(a.out.data()));
  }

private:
  std::size_t outputs_, dimensions_, kernel_elements_ = 1;
  std::int64_t groups_;
  DataType dtype_;
  bool has_bias_;
  CudaDeviceBuffer<Backend> metadata_;
  cuda_style::ConvolutionMetadata views_;
};

Support qualify(const Context &context, const Contract::Args &args) {
  int current = -1;
  cudaDeviceProp properties{};
  if (context.device.type() != device || Backend::GetDevice(&current) != Backend::kSuccess ||
      current != context.device.index() ||
      cudaGetDeviceProperties(&properties, current) != cudaSuccess ||
      properties.maxThreadsPerBlock < 128 || properties.maxGridSize[0] <= 0)
    return Support::No("Hygon convolution requires its owning device");
  int owner = -1;
  if (context.stream && (hipStreamGetDevice(context.stream, &owner) != 0 || owner != current))
    return Support::No("Hygon convolution requires a stream on the owning device");
  const unsigned block = properties.maxThreadsPerBlock >= 256 ? 256 : 128;
  const auto count = args.out.numel();
  if (count > std::numeric_limits<unsigned>::max() ||
      (count && (count - 1) / block + 1 > static_cast<std::size_t>(properties.maxGridSize[0])))
    return Support::No("Hygon convolution exceeds the native grid/index range");
  return Support::Yes();
}

struct hygon_dtk_convolution final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_convolution::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.hygon.convolution.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return qualify(context, args);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return prepare_convolution(args, attrs);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

std::unique_ptr<sdk::Kernel<contracts::Convolution>>
prepare_convolution(const contracts::Convolution::Args &args,
                    const contracts::Convolution::Attrs &attrs) {
  if (use_ordered_3x3(args, attrs))
    return std::make_unique<Ordered3x3Plan>();
  if (use_patch_convolution(args, attrs)) {
    if (args.input.dtype() == DataType::kBFloat16)
      return std::make_unique<PatchConvolutionPlan<TypeMapType<device, DataType::kBFloat16>>>();
    return std::make_unique<PatchConvolutionPlan<float>>();
  }
  return std::make_unique<ConvolutionPlan>(args, attrs);
}
} // namespace infini::ops::hygon

using hygon_dtk_convolution = ::infini::ops::hygon::hygon_dtk_convolution;
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_convolution)
