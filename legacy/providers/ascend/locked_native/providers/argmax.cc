#include <infini/ops/compat/generated.h>

#include "../../../../../providers/ascend/aclnn/argmax/repeatable.h"

namespace infini::ops {

template <>
class Operator<Argmax, Device::Type::kAscend> : public Argmax {
public:
  Operator(const Tensor input, const std::optional<int64_t> dim, const bool keepdim, Tensor out)
      : Argmax(input, dim, keepdim, out), submission_(input, out) {
    assert(input.ndim() == 1 && input.numel() > 0 && input.IsContiguous() &&
           !dim.has_value() && !keepdim && out.ndim() == 0 &&
           out.numel() == 1 && out.dtype() == DataType::kInt64 &&
           (input.dtype() == DataType::kFloat16 ||
            input.dtype() == DataType::kBFloat16 ||
            input.dtype() == DataType::kFloat32) &&
           "Ascend `Argmax` provider 0 supports contiguous 1D float logits, "
           "no dim, keepdim=false, and a scalar int64 output");
    submission_.prepare(static_cast<std::int64_t>(input.numel()));
  }

  void operator()(const Tensor input, const std::optional<int64_t>, const bool,
                  Tensor out) const override {
    submission_.run(static_cast<aclrtStream>(stream_), input, out);
  }

private:
  ascend::aclnn::RepeatableArgmaxSubmission submission_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;

void register_argmax(sdk::Registry &registry) {
  compat::add_overload<Argmax, Operator<Argmax, device>, compat::ArgmaxOverload0>(
      registry, "Argmax", "pilot.ascend.argmax.0", device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_argmax final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_argmax(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_argmax)
