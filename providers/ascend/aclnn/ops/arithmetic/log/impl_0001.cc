#include <infini/ops/source_provider.h>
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
using Op = contracts::Log;
constexpr auto device = Device::Type::kAscend;

struct Impl final : sdk::Implementation<Op> {
  ascend::aclnn::EagerWorkspace eager_;
  static std::string provider_id() { return std::string("ascend.aclnn.log:").append(Op::hash); }

  static Support supports(const Context &context, const Args &args, const Attrs &) {
    int current = -1;
    if (context.device.type() != device || !context.stream ||
        !args.input.IsContiguous() || !args.out.IsContiguous() ||
        aclrtGetDevice(&current) != ACL_SUCCESS || current != context.device.index())
      return Support::No("Ascend Log requires contiguous FP32 tensors and active device stream");
    return Support::Yes();
  }

  Impl(const Context &, const Args &args, const Attrs &) : input_(args.input), output_(args.out) {}

  void execute(const Context &context, const Args &args,
               const Attrs &) override {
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
    auto *scratch = eager_.get(context, bytes);
    check(alias ? aclnnInplaceLog(scratch, bytes, executor, stream)
                : aclnnLog(scratch, bytes, executor, stream),
          "Ascend Log submission");
  }

private:
  AclTensorCache input_, output_;
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Impl)
