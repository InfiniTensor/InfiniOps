#include <infini/ops/contracts/masked_fill_scalar.h>

#include "../common/launch.h"
#include <aclnnop/aclnn_masked_fill_scalar.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::MaskedFillScalar;
using ascend::aclnn::bind;
using ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;

class MaskedFillPlan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  MaskedFillPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : mask_(std::vector<std::int64_t>(args.mask.shape().begin(), args.mask.shape().end()), ACL_BOOL, nullptr),
        out_(args.out), value_(attrs.value),
        scalar_(aclCreateScalar(&value_, ACL_DOUBLE), aclDestroyScalar) {
    if (!scalar_)
      throw std::runtime_error("Ascend MaskedFillScalar could not create its scalar");
  }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    const auto stream = static_cast<aclrtStream>(context.stream);
    auto *out = bind(out_, args.out);
    std::uint64_t workspace_bytes = 0;
    aclOpExecutor *raw_executor = nullptr;
    const auto status = aclnnInplaceMaskedFillScalarGetWorkspaceSize(
        out, bind(mask_, args.mask), scalar_.get(), &workspace_bytes, &raw_executor);
    std::unique_ptr<aclOpExecutor, decltype(&aclDestroyAclOpExecutor)> executor(
        raw_executor, aclDestroyAclOpExecutor);
    check(status, "prepare ACLNN MaskedFillScalar");
    if (!executor)
      throw std::runtime_error("ACLNN MaskedFillScalar returned no executor");
    auto *workspace = eager_.get(context, workspace_bytes);
    if (args.input.data() != args.out.data()) {
      const auto bytes = args.out.numel() * args.out.element_size();
      check(aclrtMemcpyAsync(const_cast<void *>(args.out.data()), bytes, args.input.data(), bytes,
                             ACL_MEMCPY_DEVICE_TO_DEVICE, stream), "copy ACLNN MaskedFillScalar input");
    }
    check(aclnnInplaceMaskedFillScalar(workspace, workspace_bytes, executor.release(), stream),
          "submit ACLNN MaskedFillScalar");
  }

private:
  ascend::AclTensorCache mask_, out_;
  double value_;
  std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> scalar_;
};

struct ascend_aclnn_masked_fill_scalar final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_masked_fill_scalar::publish(sdk::Registry &registry) {
  const auto id = std::string("ascend.aclnn.masked_fill_scalar:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
      const auto dtype = args.input.dtype();
      int active = -1;
      if (context.device.type() != device || !context.stream ||
          aclrtGetDevice(&active) != ACL_SUCCESS || active != context.device.index())
        return Support::No("Ascend MaskedFillScalar requires the active device and stream");
      if ((dtype != DataType::kFloat32 && dtype != DataType::kBFloat16 && dtype != DataType::kFloat16) ||
          args.input.shape() != args.out.shape() || !args.input.IsContiguous() ||
          !args.mask.IsContiguous() || !args.out.IsContiguous())
        return Support::No("Ascend MaskedFillScalar requires contiguous input, mask and output without input expansion");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
      return std::make_unique<MaskedFillPlan>(args, attrs);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_masked_fill_scalar)
