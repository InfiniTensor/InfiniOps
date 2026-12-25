#include "native/cuda/metax/ops/topk_softmax/kernel.h"
#include <infini/ops/compat/generated.h>

#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.topk_softmax.0";
constexpr int block_size = 256;
using Native = Operator<TopkSoftmax, device>;
using Backend = Runtime<device>;

class CanonicalTopkSoftmax final : public TopkSoftmax {
public:
  CanonicalTopkSoftmax(const Config &config, Tensor input,
                      std::optional<Tensor> bias, std::optional<Tensor> padding,
                      bool renormalize, Tensor weights, Tensor indices,
                      Tensor token_indices)
      : TopkSoftmax(input, bias, padding, renormalize, weights, indices,
                    token_indices) {
    softcap_ = TopkSoftmaxConfig::SoftcapFrom(config);
    min_sum_ = TopkSoftmaxConfig::MinSumFrom(config);
  }

  void operator()(Tensor input, std::optional<Tensor> bias,
                  std::optional<Tensor> padding, bool renormalize, Tensor weights,
                  Tensor indices, Tensor token_indices) const override {
    ValidateCallMetadata(input, bias, padding, renormalize, weights, indices,
                         token_indices);
    if (!num_tokens_)
      return;
    using InputTypes = ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;
    using IndexTypes = List<DataType::kInt32, DataType::kUInt32, DataType::kInt64>;
    const auto stream = static_cast<Backend::Stream>(stream_);
    DispatchFunc<InputTypes, IndexTypes>(
        {static_cast<std::int64_t>(input_dtype_), static_cast<std::int64_t>(index_dtype_)},
        [&](auto types) {
          using Input = TypeMapType<device, ListGet<0>(types)>;
          using Index = TypeMapType<device, ListGet<1>(types)>;
          topk_softmax_detail::TopkSoftmaxKernel<block_size, device, Input, Index>
              <<<static_cast<unsigned>(num_tokens_), block_size, 0, stream>>>(
                  static_cast<const Input *>(input.data()),
                  bias ? static_cast<const float *>(bias->data()) : nullptr,
                  padding ? static_cast<const std::uint8_t *>(padding->data()) : nullptr,
                  static_cast<float *>(weights.data()), static_cast<Index *>(indices.data()),
                  static_cast<std::int32_t *>(token_indices.data()),
                  static_cast<std::int32_t>(num_tokens_), static_cast<std::int32_t>(num_experts_),
                  static_cast<std::int32_t>(topk_), renormalize_, softcap_, min_sum_);
        },
        "MetaX typed TopkSoftmax");
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess)
      throw std::runtime_error(mcGetErrorString(status));
  }
};

struct Mapping : compat::TopkSoftmaxCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args,
                          const Contract::Attrs &) {
    for (const auto *tensor : {&args.input, &args.weights, &args.indices,
                              &args.token_indices, args.bias ? &*args.bias : nullptr,
                              args.padding ? &*args.padding : nullptr}) {
      if (tensor && !tensor->IsContiguous())
        return Support::No("MetaX TopkSoftmax requires contiguous storage");
    }
    int current = -1, max_grid = 0, max_threads = 0;
    if (mcGetDevice(&current) != mcSuccess || current != context.device.index() ||
        mcDeviceGetAttribute(&max_grid, mcDeviceAttributeMaxGridDimX, current) != mcSuccess ||
        mcDeviceGetAttribute(&max_threads, mcDeviceAttributeMaxThreadsPerBlock, current) != mcSuccess ||
        max_grid <= 0 || max_threads < block_size)
      return Support::No("MetaX TopkSoftmax requires its owning device and launch geometry");
    constexpr auto limit = std::size_t{std::numeric_limits<std::int32_t>::max()};
    const auto tokens = args.input.size(0);
    if (tokens > limit || tokens > static_cast<std::size_t>(max_grid) ||
        args.input.size(1) > limit - block_size ||
        (tokens && args.weights.size(1) > limit / tokens))
      return Support::No("MetaX TopkSoftmax exceeds the kernel grid/index range");
    return Support::Yes();
  }
};

struct metax_pilot_topk_softmax final {
  static void publish(sdk::Registry &registry);
};

void metax_pilot_topk_softmax::publish(sdk::Registry &registry) {
  compat::add_overload<TopkSoftmax, Native, compat::TopkSoftmaxOverload0>(
      registry, "TopkSoftmax", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_canonical_native_view<TopkSoftmax, CanonicalTopkSoftmax, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_topk_softmax)
