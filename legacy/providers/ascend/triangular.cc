#include <infini/ops/compat/generated.h>

#include "../../../providers/ascend/aclnn/triangular/execution.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;

template <class Key, bool Upper>
class LegacyTriangular final : public Key {
public:
  using Key::Key;

  void operator()(Tensor input, std::int64_t diagonal, Tensor out) const override {
    ascend::aclnn::submit_triangular<Upper>(static_cast<aclrtStream>(this->stream_),
                                          input, diagonal, out, poisoned_);
  }

private:
  mutable bool poisoned_ = false;
};

void register_triangular(sdk::Registry &registry) {
  compat::add_overload<Tril, LegacyTriangular<Tril, false>, compat::TrilOverload0>(
      registry, "Tril", "pilot.ascend.tril.0", device, 0, compat::legacy_interface_only);
  compat::add_overload<Triu, LegacyTriangular<Triu, true>, compat::TriuOverload0>(
      registry, "Triu", "pilot.ascend.triu.0", device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_triangular final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_triangular(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_triangular)
