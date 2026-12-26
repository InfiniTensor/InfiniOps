#include <infini/ops/contracts/convolution.h>

#include "../common/primary_handle.h"
#include "../stream_context.h"
#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/ops/convolution/kernel.cuh"
#include "submission.h"

#include <algorithm>
#include <limits>

namespace infini::ops::metax {
namespace {
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;
} // namespace

void submit_convolution(void *stream, const cuda_style::ConvolutionMetadata &views,
                        const ConvolutionLaunch &launch, const void *input,
                        const void *weight, const void *bias, void *out) {
  const auto threads = std::min(RuntimeUtils<device>::GetOptimalBlockSize(), 1024);
  const auto width = std::min(static_cast<std::size_t>(threads), launch.outputs);
  const auto grid = static_cast<unsigned>((launch.outputs - 1) / width + 1);
  const auto cuda_stream = static_cast<Backend::Stream>(stream);
  using Storage = ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;
  DispatchFunc<Storage, List<128, 256, 512, 1024>>(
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

// A stream can be rebound within the preparing context. A different context
// on the same ordinal cannot reuse this plan or its device metadata.
class ContextBoundConvolution : public sdk::Implementation<Contract> {
public:
  Support binding_support(const Context &) const final {
    if (!owner_.context || !(owner_ == current_context()))
      return Support::No("MetaX convolution requires its preparing context");
    return Support::Yes();
  }

protected:
  static void check_launch() {
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess)
      throw std::runtime_error(std::string("MetaX convolution: ") + mcGetErrorString(status));
  }

private:
  const ContextIdentity owner_ = current_context();
};

// Dense NCHW. Each lane computes two independent outputs, both following
// the pinned kernel's bias-first, CI/KH/KW reduction order.
template <int side>
__global__ void spatial3(const float *input, const float *weight, const float *bias,
                         float *out, int cin, int cout) {
  constexpr int area = side * side;
  const int lane = blockIdx.x * blockDim.x + threadIdx.x;
  if constexpr (side == 2) {
    // Each output sees the whole input plane. Map one output row to a
    // lane and shift the filter window instead of testing nine borders.
    const int oc = lane / 64;
    const int n = lane % 32;
    const int y = lane / 32 % 2;
    float left = bias[oc], right = left;
    for (int c = 0; c < cin; ++c) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int i = (n * cin + c) * 4 + r * 2;
        const int k = (oc * cin + c) * 9 + (r + 1 - y) * 3;
        left += input[i] * weight[k + 1];
        right += input[i] * weight[k];
        left += input[i + 1] * weight[k + 2];
        right += input[i + 1] * weight[k + 1];
      }
    }
    const int dst = (n * cout + oc) * 4 + y * 2;
    out[dst] = left;
    out[dst + 1] = right;
    return;
  }

  // Larger planes share each input tap across a pair of output channels.
  const int pixel = lane % area;
  // For small planes, keep a filter pair uniform across adjacent samples.
  const int channel = side == 4 ? lane / (area * 32) * 2 : (lane / area * 2) % cout;
  const int batch = side == 4 ? lane / area % 32 : lane / area * 2 / cout;
  const int row = pixel / side;
  const int col = pixel % side;
  float a = bias[channel];
  float b = bias[channel + 1];
  for (int c = 0; c < cin; ++c) {
#pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
#pragma unroll
      for (int dx = -1; dx <= 1; ++dx) {
        // Skip padding entirely: zero times an infinite weight is not zero.
        if (static_cast<unsigned>(row + dy) < side && static_cast<unsigned>(col + dx) < side) {
          const float x = input[(batch * cin + c) * area + pixel + dy * side + dx];
          const int k = (channel * cin + c) * 9 + (dy + 1) * 3 + dx + 1;
          a += x * weight[k];
          b += x * weight[k + cin * 9];
        }
      }
    }
  }
  out[(batch * cout + channel) * area + pixel] = a;
  out[(batch * cout + channel + 1) * area + pixel] = b;
}

constexpr int spatial_threads = 256;

template <int side>
class Spatial3Plan final : public ContextBoundConvolution {
public:
  void execute(const Context &context, const Contract::Args &a,
               const Contract::Attrs &) override {
    const auto blocks = static_cast<unsigned>(a.out.numel() / (2 * spatial_threads));
    check_launch();
    spatial3<side><<<blocks, spatial_threads, 0, static_cast<Backend::Stream>(context.stream)>>>(
        static_cast<const float *>(a.input.data()), static_cast<const float *>(a.weight.data()),
        static_cast<const float *>(a.bias->data()),
        static_cast<float *>(const_cast<void *>(a.out.data())),
        static_cast<int>(a.input.size(1)), static_cast<int>(a.out.size(1)));
    check_launch();
  }
};

std::unique_ptr<sdk::Kernel<Contract>> spatial_plan(const Contract::Args &a,
                                                    const Contract::Attrs &attrs) {
  if (a.input.dtype() != DataType::kFloat32 || a.input.ndim() != 4 || !a.bias ||
      !a.input.IsContiguous() || !a.weight.IsContiguous() || !a.bias->IsContiguous() ||
      !a.out.IsContiguous() || attrs.groups != 1 || a.weight.size(2) != 3 ||
      a.weight.size(3) != 3 || a.input.size(0) != 32 || a.input.size(2) != a.input.size(3) ||
      RuntimeUtils<device>::GetOptimalBlockSize() < spatial_threads)
    return nullptr;
  for (int i = 0; i < 2; ++i)
    if (attrs.padding[i] != 1 || attrs.stride[i] != 1 || attrs.dilation[i] != 1)
      return nullptr;

  // Whole blocks, even channel pairs and bounded 32-bit offsets in every case.
  const auto cin = a.input.size(1);
  const auto cout = a.out.size(1);
  const auto side = a.input.size(2);
  if (side == 32 && cin == 3 && cout == 64)
    return std::make_unique<Spatial3Plan<32>>();
  if (side == 16 && cin == 64 && cout == 128)
    return std::make_unique<Spatial3Plan<16>>();
  if (side == 8 && (cin == 128 || cin == 256) && cout == 256)
    return std::make_unique<Spatial3Plan<8>>();
  if (side == 4 && (cin == 256 || cin == 512) && cout == 512)
    return std::make_unique<Spatial3Plan<4>>();
  if (side == 2 && cin == 512 && cout == 512)
    return std::make_unique<Spatial3Plan<2>>();
  return nullptr;
}

// A block computes 64 output channels by 64 flattened patches. Each lane
// retains its 4x4 outputs for the full reduction in the pinned kernel's order.
constexpr int tile = 64;
constexpr int patch = 14;
constexpr int lane_width = 16;
constexpr int lanes = lane_width * lane_width;
constexpr int outputs_per_axis = tile / lane_width;

using PatchValue = TypeMapType<device, DataType::kBFloat16>;

template <int width>
__global__ void patch_convolution(const PatchValue *input, const PatchValue *weight,
                                  const PatchValue *bias, PatchValue *out) {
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
          acc[i][j] += pixels[x + lane_width * j][col] * filters[y + lane_width * i][col];
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < outputs_per_axis; ++i) {
#pragma unroll
    for (int j = 0; j < outputs_per_axis; ++j)
      out[(first_channel + y + lane_width * i) * patches + first_patch + x + lane_width * j] =
          Convert::Cast<PatchValue>(acc[i][j]);
  }
}

bool use_patch_convolution(const Contract::Args &a, const Contract::Attrs &attrs) {
  if (a.input.dtype() != DataType::kBFloat16 || a.input.ndim() != 4 || attrs.groups != 1 ||
      a.input.size(0) != 1 || a.input.size(1) != 3 ||
      a.weight.size(2) != patch || a.weight.size(3) != patch ||
      !a.input.IsContiguous() || !a.weight.IsContiguous() || !a.out.IsContiguous() ||
      (a.bias && !a.bias->IsContiguous()))
    return false;
  // The validated outputs have 24x24, 32x32 or 64x64 patches, all whole tiles.
  const auto side = a.input.size(2);
  const auto channels = a.weight.size(0);
  const bool supported = (channels == 1024 && (side == 336 || side == 448)) ||
                         (channels == 1152 && side == 896);
  return supported && a.input.size(3) == side &&
         attrs.stride[0] == patch && attrs.stride[1] == patch &&
         attrs.padding[0] == 0 && attrs.padding[1] == 0 &&
         attrs.dilation[0] == 1 && attrs.dilation[1] == 1 &&
         RuntimeUtils<device>::GetOptimalBlockSize() >= lanes;
}

template <int width>
class PatchConvolutionPlan final : public ContextBoundConvolution {
public:
  void execute(const Context &context, const Contract::Args &a,
               const Contract::Attrs &) override {
    const auto blocks = static_cast<unsigned>(a.out.numel() / (tile * tile));
    check_launch();
    patch_convolution<width><<<blocks, lanes, 0, static_cast<Backend::Stream>(context.stream)>>>(
        static_cast<const PatchValue *>(a.input.data()),
        static_cast<const PatchValue *>(a.weight.data()),
        a.bias ? static_cast<const PatchValue *>(a.bias->data()) : nullptr,
        static_cast<PatchValue *>(const_cast<void *>(a.out.data())));
    check_launch();
  }
};

class ConvolutionPlan final : public ContextBoundConvolution {
public:
  ConvolutionPlan(const Contract::Args &a, const Contract::Attrs &attrs)
      : outputs_(a.out.numel()), dimensions_(a.input.ndim() - 2), groups_(attrs.groups),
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
    check_launch();
    submit_convolution(context.stream, views_,
                       {outputs_, dimensions_, kernel_elements_, groups_, a.out.dtype(),
                        a.bias.has_value()},
                       a.input.data(), a.weight.data(), a.bias ? a.bias->data() : nullptr,
                       const_cast<void *>(a.out.data()));
    check_launch();
  }

private:
  std::size_t outputs_, dimensions_, kernel_elements_ = 1;
  std::int64_t groups_;
  CudaDeviceBuffer<Backend> metadata_;
  cuda_style::ConvolutionMetadata views_;
};

Support qualify(const Context &context, const Contract::Args &args) {
  int current = -1, max_grid = 0, max_threads = 0;
  const auto block = RuntimeUtils<device>::GetOptimalBlockSize();
  if (mcGetDevice(&current) != mcSuccess || current != context.device.index() ||
      mcDeviceGetAttribute(&max_grid, mcDeviceAttributeMaxGridDimX, current) != mcSuccess ||
      mcDeviceGetAttribute(&max_threads, mcDeviceAttributeMaxThreadsPerBlock, current) != mcSuccess ||
      max_grid <= 0 || max_threads < block)
    return Support::No("MetaX convolution requires its owning device and launch geometry");
  if (!current_context().context || (context.stream && !owns_stream(context)))
    return Support::No("MetaX convolution requires a stream in the active context");
  const auto count = args.out.numel();
  constexpr auto index_limit =
      std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  // The fixed kernel forms its linear index in unsigned device arithmetic.
  if (count > index_limit ||
      (count && (count - 1) / block + 1 > static_cast<std::size_t>(max_grid)))
    return Support::No("MetaX convolution exceeds the kernel grid/index range");
  return Support::Yes();
}

struct metax_maca_convolution final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_convolution::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.convolution.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return qualify(context, args);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs)
          -> std::unique_ptr<sdk::Kernel<Contract>> {
        if (use_patch_convolution(args, attrs)) {
          switch (args.out.size(3)) {
          case 24: return std::make_unique<PatchConvolutionPlan<24>>();
          case 32: return std::make_unique<PatchConvolutionPlan<32>>();
          case 64: return std::make_unique<PatchConvolutionPlan<64>>();
          }
        }
        if (auto plan = spatial_plan(args, attrs))
          return plan;
        return std::make_unique<ConvolutionPlan>(args, attrs);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace
} // namespace infini::ops::metax

using metax_maca_convolution = ::infini::ops::metax::metax_maca_convolution;
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_convolution)
