#include <infini/ops/contracts/cast.h>

#include "../execution.h"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Cast;
using ascend::aclnn::bind;
using ascend::aclnn::CastSubmission;
constexpr auto device = Device::Type::kAscend;

class CastPlan final : public sdk::Implementation<Contract> {
public:
  explicit CastPlan(const Contract::Args &args)
      : submission_(args.input, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    auto stream = static_cast<aclrtStream>(context.stream);
    submission_.run(stream, args.input, args.out);
  }

private:
  ascend::aclnn::DescriptorExecution<CastSubmission, false> submission_;
};

// The shared dtype adapter does not describe ACL_BOOL. Both operands were
// checked contiguous, so these explicit descriptors can use dense strides.
class BoolCastPlan final : public sdk::Implementation<Contract> {
  static aclDataType dtype(const Tensor &t) {
    return t.dtype() == DataType::kBool ? ACL_BOOL : ascend::ToAclDtype(t.dtype());
  }

public:
  explicit BoolCastPlan(const Contract::Args &args)
      : input_(std::vector<std::int64_t>(args.input.shape().begin(), args.input.shape().end()),
               dtype(args.input), nullptr),
        output_(std::vector<std::int64_t>(args.out.shape().begin(), args.out.shape().end()),
                dtype(args.out), nullptr) {}

  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    auto *input = bind(input_, args.input);
    auto *output = bind(output_, args.out);
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    ascend::aclnn::check(aclnnCastGetWorkspaceSize(input, dtype(args.out), output, &bytes, &executor),
                         "Ascend boolean Cast query");
    if (!executor) throw std::runtime_error("Ascend boolean Cast missing executor");
    const auto stream = static_cast<aclrtStream>(context.stream);
    auto &scratch = ascend::GetWorkspacePool().Ensure(stream, bytes);
    ascend::aclnn::check(aclnnCast(scratch.buf, bytes, executor, stream),
                         "Ascend boolean Cast submission");
  }
private:
  ascend::AclTensorCache input_, output_;
};

void register_cast(sdk::Registry &registry) {
  const std::string id = std::string("pilot.ascend.cast.0:") + Contract::hash;
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
         const auto from = args.input.dtype();
         const auto to = args.out.dtype();
         const auto floating = [](DataType type) {
           return type == DataType::kFloat16 || type == DataType::kFloat32 ||
                  type == DataType::kBFloat16;
         };
         const auto integer = [](DataType type) {
           return type == DataType::kInt32 || type == DataType::kInt64;
         };
         const auto supported = from != to &&
             ((floating(from) && floating(to)) || (integer(from) && integer(to)) ||
              (integer(from) && to == DataType::kFloat32) ||
              (integer(from) && to == DataType::kBool) ||
              (from == DataType::kBool && (integer(to) || to == DataType::kFloat32)));
         if (!context.stream || !supported || !args.out.numel() ||
             args.input.shape() != args.out.shape() || !args.input.IsContiguous() ||
             !args.out.IsContiguous())
           return Support::No("Ascend Cast requires a supported nonempty contiguous equal-shape conversion on an explicit stream");
         return Support::Yes();
       },
       [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
         if (args.input.dtype() == DataType::kBool || args.out.dtype() == DataType::kBool)
           return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<BoolCastPlan>(args));
         return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<CastPlan>(args));
       }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(ascend_aclnn_cast, register_cast)
