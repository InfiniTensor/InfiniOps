#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../providers/common/cuda_style/fill/submission.h"
#include <infini/ops/compat/generated.h>

#include <cassert>
#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;
constexpr char provider_id[] = "pilot.hygon.fill.0";
using Backend = Runtime<device>;

class LegacyFill final : public Fill {
public:
  LegacyFill(Tensor input, double value, Tensor out) : Fill(input, value, out), submission_(out) {}

  void operator()(Tensor, double value, Tensor out) const override {
    submission_.run(static_cast<Backend::Stream>(stream_), out, value);
  }

  void operator()(Tensor, Tensor, Tensor) const override {
    assert(false && "The CUDA `Fill` provider does not support Tensor values.");
  }

  static bool supports(const Tensor &input, double value, const Tensor &out) {
    constexpr auto limit =
        std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
    std::size_t elements = 0;
    return rules::unary_detail::element_count(out, elements) &&
           elements <= limit && Fill::supports(input, value, out) &&
           rules::scalar_detail::scalar_in_domain(out, value) &&
           bool(rules::unary_detail::validate_storage(
               out, out, true, rules::unary_detail::Aliasing::ExactInput));
  }
private:
  cuda_style::FillSubmission<Backend> submission_;
};

void register_fill(sdk::Registry &registry) {
  compat::add_overload<Fill, LegacyFill, compat::FillOverload0>(
      registry, "Fill", provider_id, device, 0);
}
} // namespace

struct hygon_pilot_fill final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_fill(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_pilot_fill)
