#include <infini/ops/compat/generated.h>

#include "../../../providers/ascend/aclnn/softmax/submission.h"

namespace infini::ops {

// Adapt the fixed 1ca4777 Ascend Softmax object to the shared ACLNN launcher.
template <>
class Operator<Softmax, Device::Type::kAscend> : public Softmax {
public:
  Operator(const Tensor input, const int64_t dim,
           const std::optional<DataType> dtype, Tensor out)
      : Softmax(input, dim, dtype, out),
        submission_(validate_tensor(input), dim_, validate_tensor(out)) {
    assert(input_shape_ == out_shape_ &&
           "`Softmax` input and output shapes must match");
    assert(dim_ >= 0 && dim_ < static_cast<int64_t>(ndim_) &&
           "`Softmax` dim out of range");
    assert(!dtype_.has_value() || dtype_.value() == out_type_);
    assert(input_type_ == out_type_ &&
           "`Softmax` Ascend provider requires matching input and output dtypes");
    assert(input.device() == out.device() &&
           "`Softmax` input and output devices must match");
    assert(supported_dtype(input_type_) &&
           "`Softmax` Ascend provider supports float16, bfloat16, and float32");
    assert(!out.HasBroadcastDim() &&
           "`Softmax` output must not have broadcasted dimensions");
  }

  void operator()(const Tensor input, const int64_t dim,
                  const std::optional<DataType> dtype, Tensor out) const override {
    assert((dim < 0 ? dim + static_cast<int64_t>(input.ndim()) : dim) == dim_ &&
           "`Softmax` dim changed after descriptor creation");
    assert(dtype == dtype_ && "`Softmax` dtype changed after descriptor creation");
    if (row_count_ == 0 || dim_size_ == 0)
      return;

    submission_.run(static_cast<aclrtStream>(stream_), input, out);
  }

private:
  static bool supported_dtype(DataType type) {
    return type == DataType::kFloat16 || type == DataType::kBFloat16 ||
           type == DataType::kFloat32;
  }

  static const Tensor &validate_tensor(const Tensor &tensor) {
    assert(supported_dtype(tensor.dtype()) &&
           "`Softmax` Ascend provider supports float16, bfloat16, and float32");
    return tensor;
  }

  ascend::aclnn::DescriptorExecution<ascend::aclnn::SoftmaxSubmission, true> submission_;
};

} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;

void register_softmax(sdk::Registry &registry) {
  compat::add_overload<Softmax, Operator<Softmax, device>, compat::SoftmaxOverload0>(
      registry, "Softmax", "pilot.ascend.softmax.0", device, 0,
      compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_softmax final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_softmax(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_softmax)
