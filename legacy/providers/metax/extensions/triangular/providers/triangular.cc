#include <infini/ops/compat/generated.h>
#include "submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;

template <class Key, bool Upper>
class NativeMask final : public Key {
public:
  NativeMask(const Tensor input, std::int64_t diagonal, Tensor out)
      : Key(input, diagonal, out),
        metadata_(triangular_detail::Validate(input, diagonal, out)) {}

  static bool supports(const Tensor &input, std::int64_t diagonal, const Tensor &out) {
    try {
      triangular_detail::Validate(input, diagonal, out);
    } catch (const std::invalid_argument &) {
      return false;
    }
    return true;
  }

  bool capture_safe() const override { return false; }

  void operator()(const Tensor input, std::int64_t, Tensor out) const override {
    metax::triangular::submit<Upper>(input, out, static_cast<mcStream_t>(this->stream_), metadata_);
  }

private:
  triangular_detail::Metadata metadata_;
};

template <class CanonicalMapping>
struct Mapping : CanonicalMapping {
  using Contract = typename CanonicalMapping::Contract;
  static Support supports(const Context &context, const typename Contract::Args &args,
                          const typename Contract::Attrs &) {
    if (args.input.numel() != 0) {
      if (const auto *reason = metax::triangular::launch_rejection(
              context.device.index(), static_cast<mcStream_t>(context.stream)))
        return Support::No(reason);
    }
    return Support::Yes();
  }
};

template <class Key, class CanonicalMapping, bool Upper>
void register_mask(sdk::Registry &registry, const char *name, const char *provider_id) {
  using Native = NativeMask<Key, Upper>;
  compat::add_overload<Key, Native, typename CanonicalMapping::Invocation>(registry, name, provider_id, device, 0);
  compat::add_canonical_native_view<Key, Native, Mapping<CanonicalMapping>, true>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}

struct metax_triangular_masks final {
  static void publish(sdk::Registry &registry);
};

void metax_triangular_masks::publish(sdk::Registry &registry) {
  // These slots belong to an extension recipe. The fixed MetaX SDK lacks both.
  register_mask<Triu, compat::TriuCanonicalMapping, true>(registry, "Triu", "pilot.metax.triu.0");
  register_mask<Tril, compat::TrilCanonicalMapping, false>(registry, "Tril", "pilot.metax.tril.0");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_triangular_masks)
