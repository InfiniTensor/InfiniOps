#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/bang/triangular/submission.h"

#include <stdexcept>

namespace infini::ops {
namespace cambricon::triangular {

template <class Operation, bool Lower>
class LegacyTriangle : public Operation {
public:
  LegacyTriangle(const Tensor input, std::int64_t diagonal, Tensor out)
      : Operation(input, diagonal, out) {}

  static bool supports(const Tensor input, std::int64_t, const Tensor out) {
    return triangular::supports(input, out);
  }

  void operator()(const Tensor input, std::int64_t diagonal, Tensor out) const override {
    if (!triangular::supports(input, out) || input.shape() != this->input_shape_ ||
        input.strides() != this->input_strides_ || input.dtype() != this->input_type_ ||
        out.shape() != this->out_shape_ || out.strides() != this->out_strides_ ||
        out.dtype() != this->out_type_ || input.device().index() != this->device_index_)
      throw std::invalid_argument(Lower ? "Cambricon Tril prepared FP32 metadata changed"
                                        : "Cambricon Triu prepared FP32 metadata changed");
    submit(this->stream_, input, out, diagonal, Lower);
  }
};

} // namespace cambricon::triangular

template <> class Operator<Tril, Device::Type::kCambricon>
    : public cambricon::triangular::LegacyTriangle<Tril, true> {
public:
  using LegacyTriangle::LegacyTriangle;
};

template <> class Operator<Triu, Device::Type::kCambricon>
    : public cambricon::triangular::LegacyTriangle<Triu, false> {
public:
  using LegacyTriangle::LegacyTriangle;
};
} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCambricon;

void register_triangular(sdk::Registry &registry) {
  compat::add_overload<Tril, Operator<Tril, device>, compat::TrilOverload0>(
      registry, "Tril", "pilot.cambricon.tril.0", device, 0, compat::legacy_interface_only);
  compat::add_overload<Triu, Operator<Triu, device>, compat::TriuOverload0>(
      registry, "Triu", "pilot.cambricon.triu.0", device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_cambricon_triangular final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_triangular(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_triangular)
