#include <infini/ops/compat/generated.h>

#include "../../../providers/hygon/dtk/rms_norm/kernel.h"

#include <cassert>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;

class HygonRmsNorm final : public RmsNorm {
public:
  HygonRmsNorm(Tensor input, Tensor weight, float eps, Tensor out)
      : RmsNorm(input, weight, eps, out),
        layout_{
            static_cast<std::size_t>(nhead_), static_cast<std::size_t>(dim_),
            static_cast<std::uint32_t>(batch_size_ * nhead_),
            input_strides_.size() > 1 ? input_strides_[0] : 0,
            input_strides_.size() > 1 ? input_strides_[1] : input_strides_[0],
            out_strides_.size() > 1 ? out_strides_[0] : 0,
            out_strides_.size() > 1 ? out_strides_[1] : out_strides_[0]} {}

  HygonRmsNorm(Tensor input, Tensor weight, Tensor out)
      : HygonRmsNorm(input, weight, 1e-6f, out) {}
  using RmsNorm::operator();

  void operator()(const Tensor input, const Tensor weight, float eps, Tensor out) const override {
    assert(out.dtype() == input.dtype());
    hygon::submit_rms_norm(layout_, execution_context(out.device()), {input, weight, out}, {eps});
  }

private:
  hygon::RmsNormNativeLayout layout_;
};

void register_rms_norm(sdk::Registry &registry) {
  constexpr char id[] = "pilot.hygon.rms_norm.0";
  compat::add_pinned_overload<RmsNorm, HygonRmsNorm, compat::RmsNormOverload0, false>(
      registry, "RmsNorm", id, device, 0);
  compat::add_pinned_overload<RmsNorm, HygonRmsNorm, compat::RmsNormOverload1, false>(
      registry, "RmsNorm", id, device, 0);
}
} // namespace

struct hygon_pilot_rms_norm final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_rms_norm(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_pilot_rms_norm)
