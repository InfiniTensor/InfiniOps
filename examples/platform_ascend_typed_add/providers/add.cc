#include <infini/ops/contracts/add.h>

#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_add.h>

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Add = contracts::Add;
constexpr auto device = Device::Type::kAscend;
constexpr std::array<int64_t, 2> shape{256, 1024};
constexpr std::array<int64_t, 2> strides{shape[1], 1};
constexpr float alpha = 0.5f;

void check(int status, const char *operation) {
  if (status != 0)
    throw std::runtime_error(std::string(operation) + " failed (" +
                             std::to_string(status) + ")");
}

template <class T, auto Destroy> struct Release {
  void operator()(T *value) const noexcept { Destroy(value); }
};

using TensorDescriptor = std::unique_ptr<aclTensor, Release<aclTensor, aclDestroyTensor>>;
using ScalarDescriptor = std::unique_ptr<aclScalar, Release<aclScalar, aclDestroyScalar>>;
using Executor = std::unique_ptr<aclOpExecutor, Release<aclOpExecutor, aclDestroyAclOpExecutor>>;

TensorDescriptor descriptor() {
  TensorDescriptor result(aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT,
                                          strides.data(), 0, ACL_FORMAT_ND,
                                          shape.data(), shape.size(), nullptr));
  if (!result)
    throw std::runtime_error("CANN could not create Add tensor metadata");
  return result;
}

aclrtContext current_context(const Context &context) {
  aclrtContext owner = nullptr;
  int32_t active_device = -1;
  check(aclrtGetCurrentContext(&owner), "get Add's CANN context");
  check(aclrtGetDevice(&active_device), "get Add's current device");
  if (!owner || active_device < 0 ||
      static_cast<std::size_t>(active_device) != static_cast<std::size_t>(context.device.index()))
    throw std::invalid_argument("CANN Add requires the owning active device context");
  return owner;
}

class AddKernel final : public sdk::Kernel<Add> {
public:
  explicit AddKernel(const Context &context)
      : owner_(current_context(context)), stream_(static_cast<aclrtStream>(context.stream)),
        alpha_(aclCreateScalar(&alpha_value_, ACL_FLOAT)),
        a_(descriptor()), b_(descriptor()), out_(descriptor()) {
    if (!alpha_)
      throw std::runtime_error("CANN could not create Add alpha");
    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    check(aclnnAddGetWorkspaceSize(a_.get(), b_.get(), alpha_.get(), out_.get(),
                                  &bytes, &executor), "prepare CANN Add");
    if (!executor)
      throw std::runtime_error("CANN Add returned no executor");
    // The documented destroy API applies only after successful enablement.
    // This example qualifies the measured successful transition only.
    check(aclSetAclOpExecutorRepeatable(executor), "enable CANN Add executor reuse");
    executor_.reset(executor);
    if (bytes)
      throw std::runtime_error("This CANN Add fixture requires zero workspace");
  }

  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Add::Args &args,
               const Add::Attrs &) override {
    if (context.stream != stream_ || current_context(context) != owner_)
      throw std::invalid_argument("CANN Add plan requires its original context and stream");
    check(aclSetInputTensorAddr(executor_.get(), 0, a_.get(),
                               const_cast<void *>(args.input.data())), "bind Add input");
    check(aclSetInputTensorAddr(executor_.get(), 1, b_.get(),
                               const_cast<void *>(args.other.data())), "bind Add other");
    check(aclSetOutputTensorAddr(executor_.get(), 0, out_.get(),
                                const_cast<void *>(args.out.data())), "bind Add output");
    check(aclnnAdd(nullptr, 0, executor_.get(), stream_), "submit CANN Add");
  }

private:
  aclrtContext owner_;
  aclrtStream stream_;
  float alpha_value_ = alpha;
  ScalarDescriptor alpha_;
  TensorDescriptor a_, b_, out_;
  // Release the repeatable executor before its caller-owned descriptors.
  Executor executor_;
};

bool matches_fixture(const Tensor &tensor) {
  return tensor.dtype() == DataType::kFloat32 && tensor.ndim() == shape.size() &&
         tensor.size(0) == shape[0] && tensor.size(1) == shape[1] &&
         tensor.strides()[0] == strides[0] && tensor.strides()[1] == strides[1] &&
         reinterpret_cast<std::uintptr_t>(tensor.data()) % 64 == 0;
}

sdk::Provider<Add> provider() {
  return {
      "example.ascend.add.cann82", Add::hash,
      [](const Context &context, const Add::Args &args, const Add::Attrs &attrs) {
        if (!context.stream || attrs.alpha != alpha ||
            !matches_fixture(args.input) || !matches_fixture(args.other) || !matches_fixture(args.out))
          return Support::No("CANN Add example requires an explicit stream, 64-byte-aligned contiguous FP32 256x1024, and alpha 0.5");
        if (args.out.data() &&
            (args.out.data() == args.input.data() || args.out.data() == args.other.data()))
          return Support::No("CANN Add example requires disjoint output storage");
        return Support::Yes();
      },
      [](const Context &context, const Add::Args &, const Add::Attrs &) {
        return std::make_unique<AddKernel>(context);
      },
      device};
}
} // namespace

struct example_ascend_typed_add final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    registry.add(provider());
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, example_ascend_typed_add)
