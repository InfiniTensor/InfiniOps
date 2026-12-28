#include <infini/ops/contracts/equal_int64_scalar.h>

#include "../common/launch.h"
#include <aclnnop/aclnn_eq_scalar.h>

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
using Contract = contracts::EqualInt64Scalar;
constexpr auto device = Device::Type::kAscend;

class EqualityPlan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  EqualityPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : input_(args.input),
        output_(std::vector<std::int64_t>(args.out.shape().begin(), args.out.shape().end()),
                ACL_BOOL, nullptr),
        threshold_(attrs.threshold),
        scalar_(aclCreateScalar(&threshold_, ACL_INT64), aclDestroyScalar) {
    if (!scalar_)
      throw std::runtime_error("Ascend EqualInt64Scalar scalar creation failed");
  }

  bool capture_safe() const override { return false; }
  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    auto *input = bind(input_, args.input);
    auto *output = bind(output_, args.out);
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    const auto status = aclnnEqScalarGetWorkspaceSize(input, scalar_.get(), output, &bytes, &executor);
    check(status, "Ascend EqualInt64Scalar query");
    if (!executor)
      throw std::runtime_error("Ascend EqualInt64Scalar missing executor");
    const auto stream = static_cast<aclrtStream>(context.stream);
    auto *scratch = eager_.get(context, bytes);
    check(aclnnEqScalar(scratch, bytes, executor, stream),
          "Ascend EqualInt64Scalar submission");
  }

private:
  AclTensorCache input_, output_;
  std::int64_t threshold_;
  std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> scalar_;
};

struct ascend_aclnn_equal_int64_scalar final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_equal_int64_scalar::publish(sdk::Registry &registry) {
  const std::string id = std::string("ascend.aclnn.equal_int64_scalar:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
      int current = -1;
      if (context.device.type() != device || !context.stream ||
          !args.input.IsContiguous() || !args.out.IsContiguous() ||
          aclrtGetDevice(&current) != ACL_SUCCESS || current != context.device.index())
        return Support::No("Ascend EqualInt64Scalar requires contiguous tensors and active device stream");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
      return std::make_unique<EqualityPlan>(args, attrs);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_equal_int64_scalar)
