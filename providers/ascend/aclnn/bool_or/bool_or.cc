#include <infini/ops/contracts/bool_or.h>

#include "../common/launch.h"
#include <aclnnop/aclnn_logical_or.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::bind;
using infini::ops::ascend::aclnn::check;
using Contract = contracts::BoolOr;
constexpr auto device = Device::Type::kAscend;

std::vector<std::int64_t> shape(const Tensor &tensor) {
  return {tensor.shape().begin(), tensor.shape().end()};
}

class BoolOrPlan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  explicit BoolOrPlan(const Contract::Args &args)
      : input_(shape(args.input), ACL_BOOL, nullptr),
        other_(shape(args.other), ACL_BOOL, nullptr),
        output_(shape(args.out), ACL_BOOL, nullptr) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    auto *input = bind(input_, args.input);
    auto *other = bind(other_, args.other);
    auto *output = bind(output_, args.out);
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    check(aclnnLogicalOrGetWorkspaceSize(input, other, output, &bytes, &executor),
          "Ascend BoolOr query");
    if (!executor)
      throw std::runtime_error("Ascend BoolOr missing executor");
    const auto stream = static_cast<aclrtStream>(context.stream);
    auto *scratch = eager_.get(context, bytes);
    check(aclnnLogicalOr(scratch, bytes, executor, stream), "Ascend BoolOr submission");
  }

private:
  AclTensorCache input_, other_, output_;
};

struct ascend_aclnn_bool_or final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_bool_or::publish(sdk::Registry &registry) {
  const std::string id = std::string("ascend.aclnn.bool_or:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
      int current = -1;
      if (context.device.type() != device || !context.stream ||
          !args.input.IsContiguous() || !args.other.IsContiguous() || !args.out.IsContiguous() ||
          aclrtGetDevice(&current) != ACL_SUCCESS || current != context.device.index())
        return Support::No("Ascend BoolOr requires contiguous equal-shaped Bool tensors and active device stream");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return std::make_unique<BoolOrPlan>(args);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_bool_or)
