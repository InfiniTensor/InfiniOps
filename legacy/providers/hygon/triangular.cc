#include <infini/ops/compat/generated.h>

#include "../../../providers/hygon/dtk/triangular/submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;

template <class Key, bool Upper>
class LegacyMask final : public Key {
public:
  LegacyMask(Tensor input, std::int64_t diagonal, Tensor out)
      : Key(input, diagonal, out),
        metadata_(triangular_detail::Validate(input, diagonal, out)) {}

  static bool supports(const Tensor &input, std::int64_t diagonal, const Tensor &out) {
    try {
      triangular_detail::Validate(input, diagonal, out);
      return true;
    } catch (const std::invalid_argument &) {
      return false;
    }
  }

  void operator()(Tensor input, std::int64_t, Tensor out) const override {
    hygon::triangular::submit<Upper>(input, out, static_cast<cudaStream_t>(this->stream_),
                                     metadata_);
  }

  bool capture_safe() const override { return false; }

private:
  triangular_detail::Metadata metadata_;
};

void register_masks(sdk::Registry &registry) {
  compat::add_overload<Triu, LegacyMask<Triu, true>, compat::TriuOverload0>(
      registry, "Triu", "pilot.hygon.triu.0", device, 0);
  compat::add_overload<Tril, LegacyMask<Tril, false>, compat::TrilOverload0>(
      registry, "Tril", "pilot.hygon.tril.0", device, 0);
}
} // namespace

struct hygon_pilot_triangular final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_masks(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_pilot_triangular)
