#include <infini/ops/contracts/sub_int64_scalar.h>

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
using Contract = contracts::SubInt64Scalar;
constexpr auto device = Device::Type::kAscend;

class SubInt64Plan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  SubInt64Plan(const Contract::Args &args, const Contract::Attrs &attrs)
      : input_(args.input), output_(args.out), value_(attrs.value),
        scalar_(aclCreateScalar(&value_, ACL_INT64), aclDestroyScalar),
        alpha_(aclCreateScalar(&one_, ACL_INT64), aclDestroyScalar) {
    if (!scalar_ || !alpha_)
      throw std::runtime_error("Ascend SubInt64Scalar scalar creation failed");
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    auto *input = bind(input_, args.input);
    auto *output = bind(output_, args.out);
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    check(aclnnSubsGetWorkspaceSize(input, scalar_.get(), alpha_.get(), output, &bytes, &executor),
          "Ascend SubInt64Scalar query");
    if (!executor)
      throw std::runtime_error("Ascend SubInt64Scalar missing executor");
    const auto stream = static_cast<aclrtStream>(context.stream);
    auto *scratch = eager_.get(context, bytes);
    check(aclnnSubs(scratch, bytes, executor, stream), "Ascend SubInt64Scalar submission");
  }

private:
  AclTensorCache input_, output_;
  std::int64_t value_, one_ = 1;
  std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> scalar_, alpha_;
};

struct ascend_aclnn_sub_int64_scalar final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_sub_int64_scalar::publish(sdk::Registry &registry) {
  const std::string id = std::string("ascend.aclnn.sub_int64_scalar:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
      int current = -1;
      if (context.device.type() != device || !context.stream ||
          !args.input.IsContiguous() || !args.out.IsContiguous() ||
          aclrtGetDevice(&current) != ACL_SUCCESS || current != context.device.index())
        return Support::No("Ascend SubInt64Scalar requires contiguous tensors and active device stream");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
      return std::make_unique<SubInt64Plan>(args, attrs);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_sub_int64_scalar)
