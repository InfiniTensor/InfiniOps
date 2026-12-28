#include <infini/ops/contracts/masked_fill_prefix_tensor.h>

#include "../common/launch.h"
#include <aclnnop/aclnn_s_where.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::bind;
using infini::ops::ascend::aclnn::check;
using Contract = contracts::MaskedFillPrefixTensor;
constexpr auto device = Device::Type::kAscend;

std::vector<std::int64_t> mask_shape(const Contract::Args &args) {
  std::vector<std::int64_t> result(args.mask.shape().begin(), args.mask.shape().end());
  result.resize(args.input.ndim(), 1);
  return result;
}

class PrefixPlan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  explicit PrefixPlan(const Contract::Args &args)
      : input_(args.input), mask_(mask_shape(args), ACL_BOOL, nullptr),
        value_(args.value), output_(args.out), bytes_(args.out.numel() * args.out.element_size()) {}

  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    const auto stream = static_cast<aclrtStream>(context.stream);
    Tensor temporary(context.workspace, args.out.shape(), args.out.dtype(), context.device);
    std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> scratch_descriptor(BuildAclTensor(temporary), aclDestroyTensor);
    if (!scratch_descriptor) throw std::runtime_error("Ascend MaskedFillPrefixTensor scratch descriptor failed");
    auto *input = bind(input_, args.input);
    auto *mask = bind(mask_, args.mask);
    auto *value = bind(value_, args.value);
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    try {
      check(aclnnSWhereGetWorkspaceSize(mask, value, input, scratch_descriptor.get(), &bytes, &executor),
            "Ascend MaskedFillPrefixTensor query");
      if (!executor) throw std::runtime_error("Ascend MaskedFillPrefixTensor missing executor");
      auto *scratch = eager_.get(context, bytes);
      check(aclnnSWhere(scratch, bytes, executor, stream), "Ascend MaskedFillPrefixTensor selection");
      check(aclrtMemcpyAsync(const_cast<void *>(args.out.data()), bytes_, context.workspace, bytes_,
                             ACL_MEMCPY_DEVICE_TO_DEVICE, stream), "Ascend MaskedFillPrefixTensor copy");
      check(aclrtSynchronizeStream(stream), "Ascend MaskedFillPrefixTensor completion");
    } catch (...) {
      if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) std::terminate();
      throw;
    }
  }

private:
  AclTensorCache input_, mask_, value_, output_;
  std::size_t bytes_;
};

struct ascend_aclnn_masked_fill_prefix_tensor final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_masked_fill_prefix_tensor::publish(sdk::Registry &registry) {
  const std::string id = std::string("ascend.aclnn.masked_fill_prefix_tensor:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
      int current = -1;
      if (context.device.type() != device || !context.stream ||
          (args.input.dtype() != DataType::kInt64 && args.input.dtype() != DataType::kFloat32 &&
           args.input.dtype() != DataType::kBFloat16) ||
          !args.input.IsContiguous() || !args.mask.IsContiguous() || !args.value.IsContiguous() ||
          !args.out.IsContiguous() || args.out.numel() > std::numeric_limits<std::size_t>::max() / args.out.element_size() ||
          aclrtGetDevice(&current) != ACL_SUCCESS || current != context.device.index())
        return Support::No("Ascend MaskedFillPrefixTensor requires contiguous INT64/FP32/BF16 tensors and active device stream");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return std::make_unique<PrefixPlan>(args);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_masked_fill_prefix_tensor)
