#include <infini/ops/detail/device_properties.h>
#include "kernel.h"

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/ops/convolution/kernel.cuh"
#include "submission.h"

#include <algorithm>
#include <limits>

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
  device_properties::LaunchLimits<cudaDeviceProp> properties{};
  if (context.device.type() != device || Backend::GetDevice(&current) != Backend::kSuccess ||
      current != context.device.index() ||
      !device_properties::read(properties, current, cudaGetDeviceProperties, cudaSuccess) ||
      properties.maxThreadsPerBlock < 128 || properties.maxGridSize[0] <= 0)
    return Support::No("Hygon convolution requires its owning device");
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
  return std::make_unique<ConvolutionPlan>(args, attrs);
}
} // namespace infini::ops::hygon

using hygon_dtk_convolution = ::infini::ops::hygon::hygon_dtk_convolution;
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_convolution)
