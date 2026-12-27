#include <infini/ops/contracts/softmax_backward.h>

#include "../common/launch.h"
#include <aclnnop/aclnn_softmax_backward.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::bind;
using infini::ops::ascend::aclnn::check;
using Contract = contracts::SoftmaxBackward;
constexpr auto device = Device::Type::kAscend;

class SoftmaxBackwardPlan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  explicit SoftmaxBackwardPlan(const Contract::Args &args)
      : grad_(args.grad_output), output_(args.output), result_(args.grad_input) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    const auto rank = static_cast<int64_t>(args.output.ndim());
    const auto dim = attrs.dim < 0 ? attrs.dim + rank : attrs.dim;
    check(aclnnSoftmaxBackwardGetWorkspaceSize(bind(grad_, args.grad_output),
        bind(output_, args.output), dim, bind(result_, args.grad_input), &bytes, &executor),
        "Ascend SoftmaxBackward query");
    if (!executor) throw std::runtime_error("Ascend SoftmaxBackward missing executor");
    const auto stream = static_cast<aclrtStream>(context.stream);
    auto *scratch = eager_.get(context, bytes);
    check(aclnnSoftmaxBackward(scratch, bytes, executor, stream),
          "Ascend SoftmaxBackward submission");
  }

private:
  AclTensorCache grad_, output_, result_;
};

struct ascend_aclnn_softmax_backward final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_softmax_backward::publish(sdk::Registry &registry) {
  const std::string id = std::string("ascend.aclnn.softmax_backward:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
      int current = -1;
      const auto rank = static_cast<int64_t>(args.output.ndim());
      const auto dim = attrs.dim < 0 ? attrs.dim + rank : attrs.dim;
      if (context.device.type() != device || !context.stream ||
          args.output.dtype() != DataType::kFloat32 || !args.output.numel() ||
          dim != rank - 1 || !args.grad_output.IsContiguous() ||
          !args.output.IsContiguous() || !args.grad_input.IsContiguous() ||
          aclrtGetDevice(&current) != ACL_SUCCESS || current != context.device.index())
        return Support::No("Ascend SoftmaxBackward requires nonempty contiguous FP32 tensors, last axis and active stream");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return std::make_unique<SoftmaxBackwardPlan>(args);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_softmax_backward)
