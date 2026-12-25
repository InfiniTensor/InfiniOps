#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "dispatcher.h"
#include "native/cuda/ops/topk_softmax/kernel.cuh"
#include "submission.h"

#include <infini/ops/contracts/topk_softmax.h>

#include <limits>
#include <stdexcept>

namespace infini::ops::metax {
namespace {
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;
constexpr int topk_softmax_block_size = 256;
} // namespace

void submit_topk_softmax(void *stream, const TopkSoftmaxLaunch &launch,
                        const TopkSoftmaxBuffers &buffers, const char *dispatch_name) {
  using InputTypes = ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;
  using IndexTypes = List<DataType::kInt32, DataType::kUInt32, DataType::kInt64>;
  constexpr auto block = topk_softmax_block_size;
  const auto cuda_stream = static_cast<Backend::Stream>(stream);
  DispatchFunc<InputTypes, IndexTypes>(
      {static_cast<std::int64_t>(launch.input_type), static_cast<std::int64_t>(launch.index_type)},
      [&](auto tag) {
        using Input = TypeMapType<device, ListGet<0>(tag)>;
        using Index = TypeMapType<device, ListGet<1>(tag)>;
        topk_softmax_detail::TopkSoftmaxKernel<block, device, Input, Index>
            <<<static_cast<unsigned>(launch.tokens), block, 0, cuda_stream>>>(
                static_cast<const Input *>(buffers.input), buffers.bias, buffers.padding,
                buffers.weights, static_cast<Index *>(buffers.indices), buffers.token_indices,
                static_cast<std::int32_t>(launch.tokens), static_cast<std::int32_t>(launch.experts),
                static_cast<std::int32_t>(launch.topk), launch.renormalize,
                launch.softcap, launch.min_sum);
      },
      dispatch_name);
}

namespace {
using Contract = contracts::TopkSoftmax;

Support qualify_topk_softmax(const Context &context, const Contract::Args &args) {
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
      max_grid <= 0 || max_threads < topk_softmax_block_size)
    return Support::No("MetaX TopkSoftmax requires its owning device and launch geometry");
  constexpr auto limit = std::size_t{std::numeric_limits<std::int32_t>::max()};
  const auto tokens = args.input.size(0);
  if (tokens > limit || tokens > static_cast<std::size_t>(max_grid) ||
      args.input.size(1) > limit - topk_softmax_block_size ||
      (tokens && args.weights.size(1) > limit / tokens))
    return Support::No("MetaX TopkSoftmax exceeds the kernel grid/index range");
  return Support::Yes();
}

class TopkSoftmaxPlan final : public sdk::Implementation<Contract> {
public:
  explicit TopkSoftmaxPlan(const Contract::Args &args)
      : tokens_(args.input.size(0)), experts_(args.input.size(1)), topk_(args.weights.size(1)) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (!tokens_)
      return;
    submit_topk_softmax(
        context.stream,
        {tokens_, experts_, topk_, args.input.dtype(), args.indices.dtype(),
         attrs.renormalize, attrs.softcap, attrs.min_sum},
        {args.input.data(), args.bias ? static_cast<const float *>(args.bias->data()) : nullptr,
         args.padding ? static_cast<const std::uint8_t *>(args.padding->data()) : nullptr,
         static_cast<float *>(const_cast<void *>(args.weights.data())),
         const_cast<void *>(args.indices.data()),
         static_cast<std::int32_t *>(const_cast<void *>(args.token_indices.data()))},
        "MetaX typed TopkSoftmax");
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess)
      throw std::runtime_error(mcGetErrorString(status));
  }

private:
  const std::size_t tokens_, experts_, topk_;
};

struct metax_maca_topk_softmax final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_topk_softmax::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.topk_softmax.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return qualify_topk_softmax(context, args);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<TopkSoftmaxPlan>(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace
} // namespace infini::ops::metax

using metax_maca_topk_softmax = ::infini::ops::metax::metax_maca_topk_softmax;
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_topk_softmax)
