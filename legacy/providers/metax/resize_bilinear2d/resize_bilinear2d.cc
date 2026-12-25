#include <infini/ops/compat/generated.h>

#include "submission.h"

#include <stdexcept>

namespace {
using namespace infini::ops;
namespace native = metax::resize_bilinear2d;
using Contract = native::Contract;
using Key = UpsampleBilinear2d;

Support qualify(const Context &context, const Contract::Args &args,
                const Contract::Attrs &attrs, bool storage) {
  const auto valid = Contract::validate(context, args, attrs, storage);
  return valid ? native::supported_layout(context, args, attrs) : valid;
}

bool matches_size(const std::vector<std::int64_t> &size, const Tensor &out) {
  return size.size() == 2 && out.ndim() == 4 && size[0] > 0 && size[1] > 0 &&
         static_cast<std::uint64_t>(size[0]) == out.size(2) &&
         static_cast<std::uint64_t>(size[1]) == out.size(3);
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
    owner_ = native::require_context(context);
    layout_ = native::prepare_layout(input, out, align);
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
    if (native::require_context(context) != owner_)
      throw std::invalid_argument("MACA bilinear resize requires its prepared context");
    native::submit(context, args, layout_);
  }

private:
  Contract::Metadata prepared_;
  mcCtx_t owner_{};
  native::Layout layout_{};
};

void register_resize(sdk::Registry &registry) {
  using Invocation = compat::UpsampleBilinear2dToResizeBilinear2dCanonicalMapping::Invocation;
  compat::add_overload<Key, NativeResize, Invocation>(
      registry, "UpsampleBilinear2d", native::provider_family, native::device, 0);
}
} // namespace

struct metax_resize_bilinear2d final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_resize(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_resize_bilinear2d)
