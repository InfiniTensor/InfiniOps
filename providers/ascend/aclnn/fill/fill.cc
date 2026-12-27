#include <infini/ops/contracts/fill.h>
#include <infini/ops/contracts/fill_from_tensor.h>

#include "execution.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
using ascend::aclnn::FillOutput;
using ascend::aclnn::FillScalar;
using ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;

struct CheckedFill {
  static void descriptor(const aclTensor *tensor) {
    if (!tensor)
      throw std::runtime_error("Ascend Fill could not bind a tensor descriptor");
  }
  static void executor(const aclOpExecutor *value) {
    if (!value)
      throw std::runtime_error("Ascend Fill returned no executor");
  }
  static void status(int code, const char *operation) { check(code, operation); }
};

class ScalarFill final : public sdk::Implementation<contracts::Fill> {
public:
  ScalarFill(const contracts::Fill::Args &args,
             const contracts::Fill::Attrs &attrs)
      : out_(args.out.dtype() == DataType::kFloat64
                 ? Tensor(const_cast<void *>(args.out.data()), args.out.shape(), DataType::kInt64,
                          args.out.device(), args.out.strides())
                 : args.out) {
    if (args.out.numel()) {
      if (args.out.dtype() == DataType::kFloat64)
        scalar_.initialize_bits(attrs.value);
      else if (args.out.dtype() == DataType::kInt8)
        scalar_.initialize(static_cast<std::int8_t>(attrs.value), true);
      else
        scalar_.initialize(attrs.value, args.out.dtype() == DataType::kInt64);
      if (!scalar_.get())
        throw std::runtime_error("Ascend Fill could not create a scalar");
    }
  }

  void execute(const Context &context, const contracts::Fill::Args &args,
               const contracts::Fill::Attrs &) override {
    out_.scalar(static_cast<aclrtStream>(context.stream), scalar_.get(), args.out, &context);
  }

private:
  FillOutput<CheckedFill> out_;
  FillScalar scalar_;
};

class DeviceScalarFill final : public sdk::Implementation<contracts::FillFromTensor> {
public:
  explicit DeviceScalarFill(const contracts::FillFromTensor::Args &args)
      : value_(args.value), out_(args.out) {}

  void execute(const Context &context, const contracts::FillFromTensor::Args &args,
               const contracts::FillFromTensor::Attrs &) override {
    out_.tensor(static_cast<aclrtStream>(context.stream), value_, args.value, args.out, &context);
  }

private:
  ascend::AclTensorCache value_;
  FillOutput<CheckedFill> out_;
};

template <class Contract>
Support supports(const Context &context, const typename Contract::Args &args,
                 const typename Contract::Attrs &attrs) {
  const auto dtype = args.out.dtype();
  bool int64_scalar = false;
  if constexpr (std::is_same_v<Contract, contracts::Fill>)
    int64_scalar = dtype == DataType::kInt64;
  const bool supported = int64_scalar || dtype == DataType::kFloat32 ||
      (std::is_same_v<Contract, contracts::Fill> &&
       (dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 ||
        dtype == DataType::kInt32 || dtype == DataType::kInt8 || dtype == DataType::kFloat64)) ||
      dtype == DataType::kInt64;
  if (!context.stream || !supported || args.out.ndim() > 8)
    return Support::No("Ascend Fill requires a qualified output dtype and an explicit stream");
  return Support::Yes();
}

struct ascend_aclnn_fill final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_fill::publish(sdk::Registry &registry) {
  using Scalar = contracts::Fill;
  using DeviceScalar = contracts::FillFromTensor;
  const std::string scalar_id = std::string("pilot.ascend.fill.0:") + Scalar::hash;
  const std::string tensor_id = std::string("pilot.ascend.fill.0:") + DeviceScalar::hash;
  registry.add<Scalar>(
      {scalar_id, Scalar::hash, supports<Scalar>,
       [](const Context &, const Scalar::Args &args, const Scalar::Attrs &attrs) {
         return std::make_unique<ScalarFill>(args, attrs);
       }, device});
  registry.add<DeviceScalar>(
      {tensor_id, DeviceScalar::hash, supports<DeviceScalar>,
       [](const Context &, const DeviceScalar::Args &args, const DeviceScalar::Attrs &) {
         return std::make_unique<DeviceScalarFill>(args);
       }, device});
  registry.set_default<Scalar>(device, scalar_id);
  registry.set_default<DeviceScalar>(device, tensor_id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_fill)
