#include <infini/ops/contracts/arange.h>

#include "../common/launch.h"
#include <aclnnop/aclnn_arange.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::bind;
using infini::ops::ascend::aclnn::check;
using Contract = contracts::Arange;
constexpr auto device = Device::Type::kAscend;
using Scalar = std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)>;

class ArangePlan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  ArangePlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : output_(args.out), start_(attrs.start), end_(attrs.end), step_(attrs.step),
        start_scalar_(aclCreateScalar(&start_, ACL_INT64), aclDestroyScalar),
        end_scalar_(aclCreateScalar(&end_, ACL_INT64), aclDestroyScalar),
        step_scalar_(aclCreateScalar(&step_, ACL_INT64), aclDestroyScalar) {
    if (!start_scalar_ || !end_scalar_ || !step_scalar_)
      throw std::runtime_error("Ascend Arange scalar creation failed");
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    auto *output = bind(output_, args.out);
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    check(aclnnArangeGetWorkspaceSize(start_scalar_.get(), end_scalar_.get(),
                                    step_scalar_.get(), output, &bytes, &executor),
          "Ascend Arange query");
    if (!executor) throw std::runtime_error("Ascend Arange missing executor");
    const auto stream = static_cast<aclrtStream>(context.stream);
    auto *scratch = eager_.get(context, bytes);
    check(aclnnArange(scratch, bytes, executor, stream), "Ascend Arange submission");
  }

private:
  AclTensorCache output_;
  std::int64_t start_, end_, step_;
  Scalar start_scalar_, end_scalar_, step_scalar_;
};

struct ascend_aclnn_arange final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_arange::publish(sdk::Registry &registry) {
  const std::string id = std::string("ascend.aclnn.arange:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
      int current = -1;
      const __int128 distance = attrs.end >= attrs.start
          ? __int128(attrs.end) - attrs.start : __int128(attrs.start) - attrs.end;
      if (context.device.type() != device || !context.stream || !args.out.IsContiguous() ||
          args.out.numel() > std::size_t(std::numeric_limits<std::int32_t>::max()) ||
          distance > std::numeric_limits<std::int64_t>::max() ||
          attrs.step == std::numeric_limits<std::int64_t>::min() ||
          aclrtGetDevice(&current) != ACL_SUCCESS || current != context.device.index())
        return Support::No("Ascend Arange requires bounded integer geometry and active device stream");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
      return std::make_unique<ArangePlan>(args, attrs);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_arange)
