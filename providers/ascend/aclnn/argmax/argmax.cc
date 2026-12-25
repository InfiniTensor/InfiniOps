#include <infini/ops/contracts/argmax.h>

#include "submission.h"

#include <algorithm>

namespace {
using namespace infini::ops;
using Contract = contracts::Argmax;
using ascend::aclnn::ArgmaxSubmission;
using ascend::aclnn::bind;
using ascend::aclnn::check;
using ascend::GetWorkspacePool;
constexpr auto device = Device::Type::kAscend;

struct Executor {
  template <class Query>
  void prepare(Query query, const char *operation) {
    aclOpExecutor *result = nullptr;
    check(query(&bytes, &result), operation);
    if (!result)
      throw std::runtime_error("Ascend Argmax workspace query returned no executor");
    check(aclSetAclOpExecutorRepeatable(result), "enable Ascend Argmax executor reuse");
    handle = result;
  }

  bool destroy() const {
    return !handle || aclDestroyAclOpExecutor(handle) == ACL_SUCCESS;
  }

  aclOpExecutor *handle = nullptr;
  std::uint64_t bytes = 0;
};

class ArgmaxPlan final : public sdk::Implementation<Contract> {
public:
  ArgmaxPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : stream_(static_cast<aclrtStream>(context.stream)),
        submission_(args.input, args.out), dim_(attrs.dim.value_or(0)), keepdim_(attrs.keepdim) {
    if (dim_ < 0) dim_ += static_cast<std::int64_t>(args.input.ndim());
    std::int32_t ordinal = -1;
    check(aclrtGetCurrentContext(&owner_), "read Argmax's CANN context");
    check(aclrtGetDevice(&ordinal), "read Argmax's active device");
    if (!owner_ || ordinal < 0 || static_cast<std::size_t>(ordinal) != context.device.index())
      throw std::invalid_argument("Ascend Argmax requires the owning CANN context on the prepared device");
    if (submission_.promote) {
      std::vector<std::int64_t> shape;
      for (std::size_t i = 0; i < args.input.ndim(); ++i)
        shape.push_back(static_cast<std::int64_t>(args.input.size(i)));
      submission_.prepare_promotion(shape, nullptr);
    }
  }

  ~ArgmaxPlan() override {
    aclrtContext caller = nullptr;
    const bool in_owner = aclrtGetCurrentContext(&caller) == ACL_SUCCESS && caller &&
                          (caller == owner_ || aclrtSetCurrentContext(owner_) == ACL_SUCCESS);
    const bool argmax_released = in_owner && argmax_.destroy();
    if (argmax_released) {
      submission_.input.destroy();
      submission_.out.destroy();
      submission_.promoted.destroy();
    } else {
      submission_.input.release();
      submission_.out.release();
      submission_.promoted.release();
    }
    if (in_owner && caller != owner_)
      aclrtSetCurrentContext(caller);
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    aclrtContext current = nullptr;
    if (context.stream != stream_ || aclrtGetCurrentContext(&current) != ACL_SUCCESS ||
        current != owner_)
      throw std::invalid_argument("Ascend Argmax plan requires its original stream and CANN context");

    if (submission_.promote) {
      // The CANN cast executor can be cached internally and refuse promotion
      // to repeatable mode. Query one-shot executors with their live bindings.
      auto &staging = GetWorkspacePool().Ensure(stream_, submission_.bytes, "argmax_bf16");
      if (!staging.buf)
        throw std::runtime_error("Ascend Argmax could not allocate promotion storage");
      auto *promoted = submission_.promoted.get(staging.buf);
      if (!promoted)
        throw std::runtime_error("Ascend Argmax could not bind its promotion descriptor");
      auto *input = bind(submission_.input, args.input);
      auto *out = bind(submission_.out, args.out);
      std::uint64_t bytes = 0;
      aclOpExecutor *op = nullptr;
      check(submission_.query_cast(input, promoted, &bytes, &op), "aclnnCastGetWorkspaceSize");
      check(aclnnCast(GetWorkspacePool().Ensure(stream_, bytes).buf, bytes, op, stream_), "aclnnCast");
      op = nullptr;
      check(submission_.query_argmax(promoted, out, dim_, keepdim_, &bytes, &op),
            "aclnnArgMaxGetWorkspaceSize");
      check(aclnnArgMax(GetWorkspacePool().Ensure(stream_, bytes).buf, bytes, op, stream_), "aclnnArgMax");
      return;
    }
    if (!argmax_.handle)
      prepare_executors();
    auto *input = bind(submission_.input, args.input);
    auto *out = bind(submission_.out, args.out);
    auto *input_address = const_cast<void *>(args.input.data());
    auto *out_address = const_cast<void *>(args.out.data());
    auto &workspace = GetWorkspacePool().Ensure(stream_, argmax_.bytes);
    check(aclSetInputTensorAddr(argmax_.handle, 0, input, input_address), "bind Argmax input");
    check(aclSetOutputTensorAddr(argmax_.handle, 0, out, out_address), "bind Argmax output");
    check(aclnnArgMax(workspace.buf, argmax_.bytes, argmax_.handle, stream_), "aclnnArgMax");
  }

private:
  void prepare_executors() {
    // Query on descriptors with no data address so CANN cannot reuse an
    // executor prepared for the same live tensors by a frozen slot.
    auto *input = submission_.input.get(nullptr);
    auto *out = submission_.out.get(nullptr);
    if (!input || !out)
      throw std::runtime_error("Ascend Argmax could not create its descriptors");
    argmax_.prepare([&](auto *bytes, auto **executor) {
      return submission_.query_argmax(input, out, dim_, keepdim_, bytes, executor);
    }, "aclnnArgMaxGetWorkspaceSize");
  }

  aclrtContext owner_ = nullptr;
  aclrtStream stream_;
  ArgmaxSubmission submission_;
  std::int64_t dim_;
  bool keepdim_;
  Executor argmax_;
};

struct ascend_aclnn_argmax final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_argmax::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.ascend.argmax.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        const auto dtype = args.input.dtype();
        const auto rank = args.input.ndim();
        const bool axis = rank == 1 ? (!attrs.dim || *attrs.dim == 0 || *attrs.dim == -1)
                                    : (rank == 2 && attrs.dim && (*attrs.dim == 1 || *attrs.dim == -1));
        if (!context.stream || !axis || !args.input.numel() ||
            !args.input.IsContiguous() || !args.out.IsContiguous() ||
            (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 &&
             dtype != DataType::kBFloat16))
          return Support::No("Ascend Argmax requires contiguous floating rank-one or rank-two last-axis logits and an explicit stream");
        return Support::Yes();
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<ArgmaxPlan>(context, args, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_argmax)
