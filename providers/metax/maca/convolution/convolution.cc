#include <infini/ops/contracts/convolution.h>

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

class ConvolutionPlan final : public sdk::Implementation<Contract> {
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
    submit_convolution(context.stream, views_,
                       {outputs_, dimensions_, kernel_elements_, groups_, a.out.dtype(),
                        a.bias.has_value()},
                       a.input.data(), a.weight.data(), a.bias ? a.bias->data() : nullptr,
                       const_cast<void *>(a.out.data()));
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
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<ConvolutionPlan>(args, attrs);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace
} // namespace infini::ops::metax

using metax_maca_convolution = ::infini::ops::metax::metax_maca_convolution;
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_convolution)
