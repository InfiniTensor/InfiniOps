#include <infini/ops/contracts/cast.h>

#include "../execution.h"
#include "../../common/view_copy.h"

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

// Empty conversions never submit an ACLNN query or touch backing storage.
class EmptyCast final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &, const Args &, const Attrs &) override {}
};

class CastPlan final : public sdk::Implementation<Contract> {
public:
  explicit CastPlan(const Contract::Args &args)
      : submission_(args.input, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    auto stream = static_cast<aclrtStream>(context.stream);
    submission_.run_with_workspace(stream, scratch_slot_.on(context), args.input, args.out);
  }

private:
  ascend::aclnn::EagerWorkspace scratch_slot_;
  ascend::aclnn::DescriptorExecution<CastSubmission, false> submission_;
};

// Flatten the logical iteration order. The shared dtype adapter does not
// expose ACL_DOUBLE, so the widening conversion owns both ACL descriptors.
class WidenFloat final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
  ascend::AclTensorCache input_, output_;
  std::size_t input_bytes_, total_;
public:
  explicit WidenFloat(const Args &a)
      : input_({std::int64_t(a.input.numel())}, ACL_FLOAT, nullptr),
        output_({std::int64_t(a.out.numel())}, ACL_DOUBLE, nullptr),
        input_bytes_(a.input.IsContiguous() ? 0 : (a.input.numel() * 4 + 255) & ~std::size_t(255)),
        total_(input_bytes_ + (a.out.IsContiguous() ? 0 : a.out.numel() * 8)) {}

  std::size_t workspace_size_in_bytes() const override { return total_; }

  void execute(const Context &c, const Args &a, const Attrs &) override {
    if (total_ && (!c.workspace || c.workspace_size_in_bytes < total_))
      throw std::invalid_argument("Ascend Cast requires device scratch for non-contiguous views");
    auto *x = input_bytes_ ? c.workspace : const_cast<void *>(a.input.data());
    auto *y = total_ > input_bytes_ ? static_cast<char *>(c.workspace) + input_bytes_
                                  : const_cast<void *>(a.out.data());
    auto *in = input_.get(x), *out = output_.get(y);
    if (!in || !out) throw std::runtime_error("Ascend widening Cast cannot bind tensors");
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    ascend::aclnn::check(aclnnCastGetWorkspaceSize(in, ACL_DOUBLE, out, &bytes, &executor),
                         "Ascend widening Cast query");
    if (!executor) throw std::runtime_error("Ascend widening Cast missing executor");
    const auto stream = static_cast<aclrtStream>(c.stream);
    auto *scratch = eager_.get(c, bytes);
    if (input_bytes_) ascend::aclnn::transfer_view(c, a.input, x, false);
    ascend::aclnn::check(aclnnCast(scratch, bytes, executor, stream), "Ascend widening Cast");
    if (total_ > input_bytes_) ascend::aclnn::transfer_view(c, a.out, y, true);
  }
};

// The shared dtype adapter does not describe ACL_BOOL. Both operands were
// checked contiguous, so these explicit descriptors can use dense strides.
class BoolCastPlan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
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
    auto *scratch = eager_.get(context, bytes);
    ascend::aclnn::check(aclnnCast(scratch, bytes, executor, stream),
                         "Ascend boolean Cast submission");
  }
private:
  ascend::AclTensorCache input_, output_;
};

// A common packed permutation preserves element pairs, even when neither
// tensor is row-major. The contract has already proved output injectivity,
// so a span of exactly numel() means there are no holes or repeated reads.
bool physical_order(const Contract::Args &a) {
  const auto x = a.input.dtype(), y = a.out.dtype();
  constexpr auto f = DataType::kFloat32, b = DataType::kBFloat16;
  if (!((x == f && y == b) || (x == b && y == f)) || a.out.numel() > INT32_MAX)
    return false;
  if (a.input.IsContiguous() && a.out.IsContiguous()) return true;
  if (a.input.shape() != a.out.shape() || a.input.strides() != a.out.strides())
    return false;
  size_t span = 1;
  for (size_t d = 0; d < a.out.ndim(); ++d)
    span += (a.out.size(d) - 1) * a.out.stride(d);
  return span == a.out.numel();
}

struct ascend_aclnn_cast final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_cast::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.ascend.cast.0:") + Contract::hash;
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
         if (context.stream && !args.out.numel()) return Support::Yes();
         const auto from = args.input.dtype();
         const auto to = args.out.dtype();
         if (context.stream && from == DataType::kFloat32 && to == DataType::kFloat64 &&
             (args.out.numel() <= 4096 || (args.input.IsContiguous() && args.out.IsContiguous())))
           return Support::Yes();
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
             ((args.input.shape() != args.out.shape() || !args.input.IsContiguous() ||
               !args.out.IsContiguous()) && !physical_order(args)))
           return Support::No("Ascend Cast requires a supported packed conversion on an explicit stream");
         return Support::Yes();
       },
       [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
         if (!args.out.numel())
           return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<EmptyCast>());
         if (args.out.dtype() == DataType::kFloat64)
           return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<WidenFloat>(args));
         if (args.input.dtype() == DataType::kBool || args.out.dtype() == DataType::kBool)
           return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<BoolCastPlan>(args));
         if (args.input.shape() != args.out.shape() || !args.input.IsContiguous()) {
           // Only the ACL descriptors are flattened. Plan still validates
           // the original metadata and obtains both addresses on every run.
           const auto flat = [](const Tensor &t) {
             return Tensor(nullptr, {t.numel()}, t.dtype(), t.device());
           };
           return std::unique_ptr<sdk::Kernel<Contract>>(
               std::make_unique<CastPlan>(Contract::Args{flat(args.input), flat(args.out)}));
         }
         return std::unique_ptr<sdk::Kernel<Contract>>(std::make_unique<CastPlan>(args));
       }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_cast)
