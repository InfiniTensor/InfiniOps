#include <infini/ops/compat/generated.h>
#include "../../../providers/ascend/aclnn/fill/execution.h"

#include <cassert>

namespace infini::ops {
namespace {
struct LegacyFillValidation {
  static void descriptor(const aclTensor *) {}
  static void executor(const aclOpExecutor *) {}
  static void status([[maybe_unused]] int code, [[maybe_unused]] const char *operation) {
    assert(code == ACL_SUCCESS && operation);
  }
};
} // namespace

template <>
class Operator<Fill, Device::Type::kAscend> : public Fill {
public:
  Operator(const Tensor input, const double value, Tensor out)
      : Fill(input, value, out), out_(out) {
    validate(input, out);
    scalar_.initialize(value);
    assert(scalar_.get() && "`AscendFill` failed to create scalar.");
  }

  Operator(const Tensor input, const Tensor value, Tensor out)
      : Fill(input, value, out), value_(value), out_(out) {
    assert(value.numel() == 1 && "`AscendFill` requires a scalar Tensor value.");
    assert(value.device() == out.device() &&
           "`AscendFill` requires Tensor value and output on the same device.");
    validate(input, out);
  }

  void operator()(const Tensor, const double, Tensor out) const override {
    out_.scalar(static_cast<aclrtStream>(stream_), scalar_.get(), out);
  }

  void operator()(const Tensor, const Tensor value, Tensor out) const override {
    out_.tensor(static_cast<aclrtStream>(stream_), value_, value, out);
  }

private:
  static void validate([[maybe_unused]] const Tensor &input, [[maybe_unused]] const Tensor &out) {
    assert(input.shape() == out.shape() && "`AscendFill` requires input and output to have the same shape.");
    assert(input.dtype() == out.dtype() && "`AscendFill` requires input and output to have the same dtype.");
    assert(input.device() == out.device() && "`AscendFill` requires input and output to be on the same device.");
    assert(!out.HasBroadcastDim() && "`AscendFill` output must not have broadcast dimensions.");
    assert(out.ndim() <= 8 && "`AscendFill` does not support outputs with more than 8 dimensions.");
  }

  mutable ascend::AclTensorCache value_;
  ascend::aclnn::FillOutput<LegacyFillValidation> out_;
  ascend::aclnn::FillScalar scalar_;
};
} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;
constexpr char provider_id[] = "pilot.ascend.fill.0";
using Native = Operator<Fill, device>;

void register_fill(sdk::Registry &registry) {
  compat::add_overload<Fill, Native, compat::FillOverload0>(
      registry, "Fill", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Fill, Native, compat::FillOverload1>(
      registry, "Fill", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_fill final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_fill(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_fill)
