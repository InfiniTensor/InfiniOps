#include <infini/ops/contracts/safe_softmax.h>

#include "../../aclnn/common/status.h"
#include "../../aclnn/common/workspace_pool.h"
#include "../../common/lazy_ascendc.h"
#include "../../common/stream_binding.h"
#include "aclrtlaunch_infini_safe_softmax_rows.h"
#include "safe_softmax_rows_pin.h"

#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_softmax.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
using namespace infini::ops;
using Contract = contracts::SafeSoftmax;
using Binding = ascend::cann91::Binding;
using Launch = decltype(&aclrtlaunch_infini_safe_softmax_rows);
constexpr auto device = Device::Type::kAscend;

Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto valid = [&](const Tensor &t) {
    return t.device() == ctx.device && t.dtype() == DataType::kFloat32 &&
           t.ndim() == 2 && t.size(0) == 65536 && t.size(1) == 4096 &&
           t.IsContiguous() && reinterpret_cast<std::uintptr_t>(t.data()) % 32 == 0;
  };
  if ((attrs.dim != -1 && attrs.dim != 1) || !valid(args.input) || !valid(args.out))
    return Support::No("Ascend SafeSoftmax requires 32-byte aligned contiguous FP32 [65536,4096] rows");
  aclmdlRICaptureStatus status{};
  aclmdlRI graph = nullptr;
  // With the pinned 9.1 runtime, stream ID and capture queries also succeed
  // on a foreign context. This read-only query checks context compatibility.
  // Never change the switch or use its value to choose numerical behavior.
  std::uint32_t ignored = 0;
  if (!Binding::current(ctx).owner ||
      aclrtGetStreamOverflowSwitch(ctx.stream, &ignored) != ACL_SUCCESS ||
      aclmdlRICaptureGetInfo(ctx.stream, &status, &graph) != ACL_SUCCESS ||
      status != ACL_MODEL_RI_CAPTURE_STATUS_NONE)
    return Support::No("Ascend SafeSoftmax requires an active non-capturing 910B2C stream");
  return Support::Yes();
}

// One-shot ACLNN executors use fresh address bindings. Cache just the
// two host descriptors, with no dependency on a historical native backend.
struct Release {
  void operator()(aclTensor *descriptor) const noexcept {
    int32_t active = -1;
    if (aclrtGetDevice(&active) == ACL_SUCCESS) aclDestroyTensor(descriptor);
  }
};
using Descriptor = std::unique_ptr<aclTensor, Release>;

aclTensor *bind(Descriptor &descriptor, const Tensor &tensor) {
  void *address = const_cast<void *>(tensor.data());
  if (!descriptor) {
    constexpr std::int64_t shape[] = {65536, 4096}, strides[] = {4096, 1};
    constexpr std::int64_t elements = shape[0] * shape[1];
    descriptor.reset(aclCreateTensor(shape, 2, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, &elements, 1, address));
    if (!descriptor) throw std::runtime_error("Ascend SafeSoftmax descriptor creation failed");
  } else {
    ascend::aclnn::check(aclSetRawTensorAddr(descriptor.get(), address), "SafeSoftmax rebind");
  }
  return descriptor.get();
}

class Plan final : public sdk::Implementation<Contract> {
public:
  explicit Plan(const Context &ctx)
      : binding_(Binding::require(ctx)),
        launch_(ascend::cann91::resolve<Launch>("libinfiniops_ascend_safe_softmax_rows.so",
            INFINIOPS_SAFE_SOFTMAX_ROWS_SHA256, "aclrtlaunch_infini_safe_softmax_rows", binding_.stream)) {}

  Support binding_support(const Context &ctx) const override {
    const auto current = Binding::current(ctx);
    if (failed_ || std::this_thread::get_id() != worker_ || current.owner != binding_.owner ||
        current.stream != binding_.stream || current.stream_id != binding_.stream_id)
      return Support::No("Ascend SafeSoftmax requires a healthy plan on its original worker and stream");
    return Support::Yes();
  }

  void execute(const Context &, const Contract::Args &a, const Contract::Attrs &) override {
    // A failure after Softmax may have changed the output. Never retry this plan.
    failed_ = true;
    auto *input = bind(input_, a.input);
    auto *output = bind(output_, a.out);
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    ascend::aclnn::check(aclnnSoftmaxGetWorkspaceSize(input, 1, output, &bytes, &executor),
                         "SafeSoftmax query");
    if (!executor) throw std::runtime_error("Ascend SafeSoftmax missing executor");
    static ascend::aclnn::detail::WorkspacePool<false> pool;
    auto &workspace = pool.Ensure(binding_.stream, bytes);
    ascend::aclnn::check(aclnnSoftmax(workspace.buf, bytes, executor, binding_.stream),
                         "SafeSoftmax submission");
    const auto status = launch_(40, binding_.stream, const_cast<void *>(a.input.data()),
                                const_cast<void *>(a.out.data()));
    if (status != ACL_SUCCESS)
      throw std::runtime_error("Ascend SafeSoftmax launch failed: " + std::to_string(status));
    failed_ = false;
  }

private:
  const std::thread::id worker_ = std::this_thread::get_id();
  const Binding binding_;
  Launch launch_;
  Descriptor input_, output_;
  bool failed_ = false;
};

struct ascend_ascendc_safe_softmax final {
  static void publish(sdk::Registry &registry);
};

void ascend_ascendc_safe_softmax::publish(sdk::Registry &registry) {
  const auto id = std::string("ascend.ascendc.safe_softmax:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &ctx, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Plan>(ctx);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_ascendc_safe_softmax)
