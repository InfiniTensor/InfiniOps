#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include "submission.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace infini::ops::metax::resize_bilinear2d {
Support supported_layout(const Context &context, const Contract::Args &args,
                        const Contract::Attrs &attrs) {
  if (context.device.type() != device || args.input.device() != context.device ||
      args.out.device() != context.device)
    return Support::No("MACA bilinear resize requires operands on its device");
  if (args.input.dtype() == DataType::kFloat64 || attrs.scales_h || attrs.scales_w ||
      !args.out.IsContiguous())
    return Support::No("MACA bilinear resize requires F16/BF16/F32, a contiguous output and implicit scales");
  constexpr auto bound = std::numeric_limits<std::int32_t>::max();
  for (const auto *tensor : {&args.input, &args.out})
    if (tensor->size(2) > bound || tensor->size(3) > bound)
      return Support::No("MACA bilinear resize spatial extent exceeds the supported index range");
  return Support::Yes();
}

mcCtx_t require_context(const Context &context) {
  int ordinal = -1;
  mcCtx_t current{};
  if (mcGetDevice(&ordinal) != mcSuccess || ordinal != context.device.index() ||
      mcCtxGetCurrent(&current) != mcSuccess || !current)
    throw std::invalid_argument("MACA bilinear resize requires its active device context");
  if (context.stream) {
    mcCtx_t owner{};
    if (mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &owner) != mcSuccess || owner != current)
      throw std::invalid_argument("MACA bilinear resize requires a stream owned by its context");
  }
  return current;
}

namespace {
float coordinate_scale(std::size_t input, std::size_t output, bool align) {
  if (align)
    return output > 1 ? static_cast<float>(input - 1) / static_cast<float>(output - 1) : 0.0f;
  return static_cast<float>(input) / static_cast<float>(output);
}

template <class T>
void launch(const Context &context, const Contract::Args &args, const Layout &layout) {
  constexpr unsigned threads = 256;
  const auto count = args.out.numel();
  const auto blocks = static_cast<unsigned>(std::min<std::size_t>(1 + (count - 1) / threads, 65535));
  resize_bilinear2d_detail::UpsampleBilinear2dKernel<T>
      <<<blocks, threads, 0, static_cast<mcStream_t>(context.stream)>>>(
          static_cast<const T *>(args.input.data()),
          static_cast<T *>(const_cast<void *>(args.out.data())), layout, count);
}
} // namespace

Layout prepare_layout(const Tensor &input, const Tensor &out, bool align) {
  return {input.size(1), input.size(2), input.size(3), out.size(2), out.size(3),
          {static_cast<std::size_t>(input.stride(0)), static_cast<std::size_t>(input.stride(1)),
           static_cast<std::size_t>(input.stride(2)), static_cast<std::size_t>(input.stride(3))},
          coordinate_scale(input.size(2), out.size(2), align),
          coordinate_scale(input.size(3), out.size(3), align), align};
}

void submit(const Context &context, const Contract::Args &args, const Layout &layout) {
  switch (args.input.dtype()) {
  case DataType::kFloat16: launch<__half>(context, args, layout); break;
  case DataType::kBFloat16: launch<__maca_bfloat16>(context, args, layout); break;
  case DataType::kFloat32: launch<float>(context, args, layout); break;
  default: throw std::logic_error("invalid prepared MACA bilinear dtype");
  }
  const auto status = mcPeekAtLastError();
  if (status != mcSuccess)
    throw std::runtime_error(mcGetErrorString(status));
}
} // namespace infini::ops::metax::resize_bilinear2d

namespace {
using namespace infini::ops;
namespace native = metax::resize_bilinear2d;
using Contract = native::Contract;

class ResizePlan final : public sdk::Implementation<Contract> {
public:
  ResizePlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : owner_(native::require_context(context)),
        layout_(native::prepare_layout(args.input, args.out, attrs.align_corners)) {}

  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (native::require_context(context) != owner_)
      throw std::invalid_argument("MACA bilinear resize requires its prepared context");
    native::submit(context, args, layout_);
  }

private:
  mcCtx_t owner_;
  native::Layout layout_;
};

struct metax_maca_resize_bilinear2d final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_resize_bilinear2d::publish(sdk::Registry &registry) {
  const auto id = std::string(native::provider_family) + ":" + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, native::supported_layout,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<ResizePlan>(context, args, attrs);
      },
      native::device});
#ifdef INFINIOPS_METAX_RESIZE_LEGACY_DEFAULT
  registry.set_default<Contract>(native::device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_resize_bilinear2d)
