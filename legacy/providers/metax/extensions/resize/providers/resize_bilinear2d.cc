#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <infini/ops/compat/generated.h>
#include "device_kernel.cuh"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::ResizeBilinear2d;
using Key = UpsampleBilinear2d;
using resize_bilinear2d_detail::Layout;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.resize_bilinear2d.0";

Support qualify(const Context &context, const Contract::Args &args,
                const Contract::Attrs &attrs, bool storage) {
  const auto valid = Contract::validate(context, args, attrs, storage);
  if (!valid)
    return valid;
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

bool matches_size(const std::vector<std::int64_t> &size, const Tensor &out) {
  return size.size() == 2 && out.ndim() == 4 && size[0] > 0 && size[1] > 0 &&
         static_cast<std::uint64_t>(size[0]) == out.size(2) &&
         static_cast<std::uint64_t>(size[1]) == out.size(3);
}

float coordinate_scale(std::size_t input, std::size_t output, bool align) {
  if (align)
    return output > 1 ? static_cast<float>(input - 1) / static_cast<float>(output - 1) : 0.0f;
  return static_cast<float>(input) / static_cast<float>(output);
}

class NativeResize final : public Key {
public:
  NativeResize(Tensor input, std::vector<std::int64_t> size, bool align,
               std::optional<double> scale_h, std::optional<double> scale_w, Tensor out)
      : Key(input, size, align, scale_h, scale_w, out),
        prepared_(Contract::metadata({input, out})) {
    const Context context(input.device());
    const auto valid = qualify(context, {input, out}, {align, scale_h, scale_w}, true);
    if (!valid)
      throw std::invalid_argument(valid.reason);
    if (!matches_size(size, out))
      throw std::invalid_argument("MACA bilinear resize output_size disagrees with its output");
    owner_ = require_context(context);
    layout_ = {input.size(1), input.size(2), input.size(3), out.size(2), out.size(3),
               {static_cast<std::size_t>(input.stride(0)), static_cast<std::size_t>(input.stride(1)),
                static_cast<std::size_t>(input.stride(2)), static_cast<std::size_t>(input.stride(3))},
               coordinate_scale(input.size(2), out.size(2), align),
               coordinate_scale(input.size(3), out.size(3), align), align};
  }

  static bool supports(const Tensor &input, const std::vector<std::int64_t> &size, bool align,
                       std::optional<double> scale_h, std::optional<double> scale_w, const Tensor &out) {
    return matches_size(size, out) &&
           qualify(Context(input.device()), {input, out}, {align, scale_h, scale_w}, false);
  }

  bool capture_safe() const override { return false; }

  void operator()(Tensor input, std::vector<std::int64_t> size, bool align,
                  std::optional<double> scale_h, std::optional<double> scale_w, Tensor out) const override {
    const Contract::Args args{input, out};
    Context context(input.device());
    context.stream = stream_;
    const auto valid = qualify(context, args, {align, scale_h, scale_w}, true);
    if (!valid)
      throw std::invalid_argument(valid.reason);
    if (!Contract::matches_metadata(args, prepared_) || align != layout_.align_corners || !matches_size(size, out))
      throw std::invalid_argument("MACA bilinear resize metadata changed after preparation");
    if (require_context(context) != owner_)
      throw std::invalid_argument("MACA bilinear resize requires its prepared context");

    switch (input.dtype()) {
    case DataType::kFloat16: submit<__half>(input, out); break;
    case DataType::kBFloat16: submit<__maca_bfloat16>(input, out); break;
    case DataType::kFloat32: submit<float>(input, out); break;
    default: throw std::logic_error("invalid prepared MACA bilinear dtype");
    }
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess)
      throw std::runtime_error(mcGetErrorString(status));
  }

private:
  template <class T>
  void submit(const Tensor &input, Tensor &out) const {
    constexpr unsigned threads = 256;
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(1 + (out.numel() - 1) / threads, 65535));
    resize_bilinear2d_detail::UpsampleBilinear2dKernel<T><<<blocks, threads, 0, static_cast<mcStream_t>(stream_)>>>(
        static_cast<const T *>(input.data()), static_cast<T *>(out.data()), layout_, out.numel());
  }

  Contract::Metadata prepared_;
  mcCtx_t owner_{};
  Layout layout_{};
};

struct Mapping : compat::UpsampleBilinear2dToResizeBilinear2dCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
    return qualify(context, args, attrs, false);
  }
};

struct metax_resize_bilinear2d final {
  static void publish(sdk::Registry &registry);
};

void metax_resize_bilinear2d::publish(sdk::Registry &registry) {
  compat::add_overload<Key, NativeResize, Mapping::Invocation>(registry, "UpsampleBilinear2d", provider_id, device, 0);
  compat::add_canonical_native_view<Key, NativeResize, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_resize_bilinear2d)
