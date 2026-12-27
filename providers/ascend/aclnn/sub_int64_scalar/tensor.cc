#include <infini/ops/contracts/sub_integer.h>

#include "../common/launch.h"
#include <aclnnop/aclnn_sub.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::bind;
using infini::ops::ascend::aclnn::check;
using Contract = contracts::SubInteger;
constexpr auto device = Device::Type::kAscend;

class SubIntegerPlan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  explicit SubIntegerPlan(const Contract::Args &args)
      : input_(args.input), other_(args.other), output_(args.out),
        alpha_(aclCreateScalar(&one_, ACL_INT64), aclDestroyScalar) {
    if (!alpha_)
      throw std::runtime_error("Ascend SubInteger scalar creation failed");
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    auto *input = bind(input_, args.input);
    auto *other = bind(other_, args.other);
    auto *output = bind(output_, args.out);
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    check(aclnnSubGetWorkspaceSize(input, other, alpha_.get(), output, &bytes, &executor),
          "Ascend SubInteger query");
    if (!executor)
      throw std::runtime_error("Ascend SubInteger missing executor");
    const auto stream = static_cast<aclrtStream>(context.stream);
    auto *scratch = eager_.get(context, bytes);
    check(aclnnSub(scratch, bytes, executor, stream), "Ascend SubInteger submission");
  }

private:
  AclTensorCache input_, other_, output_;
  std::int64_t one_ = 1;
  std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> alpha_;
};

struct ascend_aclnn_sub_integer final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_sub_integer::publish(sdk::Registry &registry) {
  const std::string id = std::string("ascend.aclnn.sub_integer:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
      int current = -1;
      if (context.device.type() != device || !context.stream ||
          !args.input.IsContiguous() || !args.other.IsContiguous() || !args.out.IsContiguous() ||
          args.input.shape() != args.other.shape() ||
          aclrtGetDevice(&current) != ACL_SUCCESS || current != context.device.index())
        return Support::No("Ascend SubInteger requires contiguous tensors and active device stream");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return std::make_unique<SubIntegerPlan>(args);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_sub_integer)
