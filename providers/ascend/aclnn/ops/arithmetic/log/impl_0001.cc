#include <infini/ops/contracts/log.h>

#include "../../../common/launch.h"
#include <aclnnop/aclnn_log.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::bind;
using infini::ops::ascend::aclnn::check;
using Contract = contracts::Log;
constexpr auto device = Device::Type::kAscend;

class LogPlan final : public sdk::Implementation<Contract> {
public:
  explicit LogPlan(const Contract::Args &args) : input_(args.input), output_(args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    const bool alias = args.input.data() == args.out.data();
    auto *output = bind(output_, args.out);
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    const auto status = alias
        ? aclnnInplaceLogGetWorkspaceSize(output, &bytes, &executor)
        : aclnnLogGetWorkspaceSize(bind(input_, args.input), output, &bytes, &executor);
    check(status, "Ascend Log query");
    if (!executor) throw std::runtime_error("Ascend Log missing executor");
    const auto stream = static_cast<aclrtStream>(context.stream);
    auto &scratch = GetWorkspacePool().Ensure(stream, bytes);
    check(alias ? aclnnInplaceLog(scratch.buf, bytes, executor, stream)
                : aclnnLog(scratch.buf, bytes, executor, stream),
          "Ascend Log submission");
  }

private:
  AclTensorCache input_, output_;
};

void register_log(sdk::Registry &registry) {
  const std::string id = std::string("ascend.aclnn.log:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
      int current = -1;
      if (context.device.type() != device || !context.stream ||
          !args.input.IsContiguous() || !args.out.IsContiguous() ||
          aclrtGetDevice(&current) != ACL_SUCCESS || current != context.device.index())
        return Support::No("Ascend Log requires contiguous FP32 tensors and active device stream");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return std::make_unique<LogPlan>(args);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(ascend_aclnn_log, register_log)


