#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/div_tensor.h>

#include "../../../common/launch.h"
#include <aclnnop/aclnn_div.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::bind;
using infini::ops::ascend::aclnn::check;
using Op = contracts::DivTensor;
constexpr auto device = Device::Type::kAscend;

struct Impl final : sdk::Implementation<Op> {
  ascend::aclnn::EagerWorkspace eager_;
  static std::string provider_id() { return std::string("ascend.aclnn.div_tensor:").append(Op::hash); }

  static Support supports(const Context &context, const Args &args, const Attrs &) {
    int current = -1;
    const bool aliases_other_only = args.out.data() == args.other.data() &&
                                    args.out.data() != args.input.data();
    if (context.device.type() != device || !context.stream || aliases_other_only ||
        args.input.ndim() > 4 || args.other.ndim() > 4 || args.out.ndim() > 4 ||
        !args.input.IsContiguous() || !args.other.IsContiguous() || !args.out.IsContiguous() ||
        aclrtGetDevice(&current) != ACL_SUCCESS || current != context.device.index())
      return Support::No("Ascend DivTensor requires contiguous FP32 rank <= 4 and disjoint output or exact input alias");
    return Support::Yes();
  }

  Impl(const Context &, const Args &args, const Attrs &)
      : input_(args.input), other_(args.other), output_(args.out) {}

  void execute(const Context &context, const Args &args,
               const Attrs &) override {
    if (!args.out.numel()) return;
    const bool alias = args.input.data() == args.out.data();
    auto *output = bind(output_, args.out);
    auto *other = bind(other_, args.other);
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    const auto status = alias
        ? aclnnInplaceDivGetWorkspaceSize(output, other, &bytes, &executor)
        : aclnnDivGetWorkspaceSize(bind(input_, args.input), other, output, &bytes, &executor);
    check(status, "Ascend DivTensor query");
    if (!executor) throw std::runtime_error("Ascend DivTensor missing executor");
    const auto stream = static_cast<aclrtStream>(context.stream);
    auto *scratch = eager_.get(context, bytes);
    check(alias ? aclnnInplaceDiv(scratch, bytes, executor, stream)
                : aclnnDiv(scratch, bytes, executor, stream),
          "Ascend DivTensor submission");
  }

private:
  AclTensorCache input_, other_, output_;
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Impl)
