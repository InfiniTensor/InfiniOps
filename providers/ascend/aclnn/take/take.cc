#include <infini/ops/contracts/take.h>

#include "../common/launch.h"
#include <aclnnop/aclnn_gather_nd.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using ascend::AclTensorCache;
using ascend::aclnn::bind;
using ascend::aclnn::check;
using Contract = contracts::Take;
constexpr auto device = Device::Type::kAscend;

class TakePlan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  explicit TakePlan(const Contract::Args &args)
      : input_({static_cast<int64_t>(args.input.numel())}, ascend::ToAclDtype(args.input.dtype()), nullptr),
        output_({static_cast<int64_t>(args.out.numel())}, ascend::ToAclDtype(args.out.dtype()), nullptr),
        coordinates_({static_cast<int64_t>(args.index.numel()), 1}, ACL_INT64, nullptr) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    const auto stream = static_cast<aclrtStream>(context.stream);
    validate_indices(stream, args.index, static_cast<int64_t>(args.input.numel()));
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    check(aclnnGatherNdGetWorkspaceSize(bind(input_, args.input), bind(coordinates_, args.index),
                                        true, bind(output_, args.out), &bytes, &executor),
          "prepare Ascend Take");
    if (!executor)
      throw std::runtime_error("Ascend Take did not return an executor");
    auto *workspace = eager_.get(context, bytes);
    check(aclnnGatherNd(workspace, bytes, executor, stream), "submit Ascend Take");
  }

private:
  static void validate_indices(aclrtStream stream, const Tensor &index, int64_t length) {
    // CANN GatherNd expects valid coordinates. Check only the index control data
    // before submitting, while all tensor values stay on the device.
    std::vector<int64_t> indices(index.numel());
    const auto bytes = indices.size() * sizeof(indices.front());
    check(aclrtSynchronizeStream(stream), "wait for Ascend Take indices");
    check(aclrtMemcpy(indices.data(), bytes, index.data(), bytes,
                     ACL_MEMCPY_DEVICE_TO_HOST), "read Ascend Take indices");
    if (std::any_of(indices.begin(), indices.end(), [length](int64_t value) {
          return value < -length || value >= length;
        }))
      throw std::out_of_range("Ascend Take index is out of bounds");
  }

  AclTensorCache input_, output_, coordinates_;
};

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  int active = -1;
  if (context.device.type() != device || !context.stream ||
      aclrtGetDevice(&active) != ACL_SUCCESS || active != context.device.index())
    return Support::No("Ascend Take requires the current device and an explicit stream");
  const auto dtype = args.input.dtype();
  const bool supported_dtype = dtype == DataType::kInt32 || dtype == DataType::kInt64 ||
                               dtype == DataType::kFloat32;
  const auto limit = std::size_t(std::numeric_limits<int64_t>::max());
  if (args.input.numel() > limit ||
      args.index.numel() > limit || !args.input.IsContiguous() || !args.index.IsContiguous() ||
      !args.out.IsContiguous() || !supported_dtype)
    return Support::No("Ascend Take requires contiguous INT32, INT64, or FP32 tensors");
  return Support::Yes();
}

struct ascend_aclnn_take final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_take::publish(sdk::Registry &registry) {
  const std::string id = std::string("ascend.aclnn.take:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<TakePlan>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_take)
