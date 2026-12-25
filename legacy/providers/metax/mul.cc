#include <infini/ops/compat/generated.h>

#include "../../../providers/metax/maca/mul/submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.mul.0";
class LegacyMul final : public Mul {
public:
  LegacyMul(Tensor input, Tensor other, Tensor out)
      : Mul(input, other, out), submission_(out, input_strides_, other_strides_,
                                            is_input_contiguous_, is_other_contiguous_) {}

  void operator()(Tensor input, Tensor other, Tensor out) const override {
    submission_.run(static_cast<mcStream_t>(stream_), input.data(), other.data(), out.data());
  }

private:
  metax::MulSubmission submission_;
};

void register_mul(sdk::Registry &registry) {
  using Routes = compat::fixed_import::PinnedOverloads<
      provider_id, Mul, LegacyMul, device, 0, compat::MulOverload0>;
#ifdef INFINIOPS_FIXED_METAX_NATIVE_ROUTES
  compat::fixed_import::Assembly<Routes>::attach(registry);
#else
  Routes::add(registry);
#endif
}
} // namespace

struct metax_pilot_mul final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_mul(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_mul)
