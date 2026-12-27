#include "../pointwise/execution.h"
#include "../../../common/copy/strided_unary.h"
#include <infini/ops/contracts/softmax.h>

#include "submission.h"

#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Softmax;
constexpr auto device = Device::Type::kAscend;

class SoftmaxPlan final : public sdk::Implementation<Contract> {
public:
  SoftmaxPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : submission_(args.input,
                    attrs.dim < 0 ? attrs.dim + static_cast<int64_t>(args.input.ndim()) : attrs.dim,
                    args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run_with_workspace(static_cast<aclrtStream>(context.stream), scratch_slot_.on(context), args.input, args.out);
  }

private:
  ascend::aclnn::EagerWorkspace scratch_slot_;
  ascend::aclnn::DescriptorExecution<ascend::aclnn::SoftmaxSubmission, false> submission_;
};

class MixedSoftmax final : public sdk::Implementation<Contract> {
  static Tensor half_view(const Tensor &t, void *data) {
    return Tensor(data, t.shape(), DataType::kFloat16, t.device());
  }
  ascend::aclnn::EagerWorkspace scratch_slot_;
  ascend::aclnn::DescriptorExecution<ascend::aclnn::CastSubmission, false> cast_;
  SoftmaxPlan softmax_;
  std::size_t bytes_;
public:
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    int active = -1;
    if (!ctx.stream || aclrtGetDevice(&active) != ACL_SUCCESS || active != int(ctx.device.index()) ||
        a.input.dtype() != DataType::kFloat32 || a.out.dtype() != DataType::kFloat16 ||
        !a.input.ndim() || a.input.ndim() > 8 || !a.input.IsContiguous() || !a.out.IsContiguous() ||
        !a.out.numel() || a.out.numel() > std::size_t(INT32_MAX))
      return Support::No("mixed Softmax requires dense FP32 to FP16 on the active stream");
    return Support::Yes();
  }
  MixedSoftmax(const Context &, const Args &a, const Attrs &v)
      : cast_(a.input, half_view(a.input, nullptr)),
        softmax_({half_view(a.input, nullptr), a.out}, v),
        bytes_(a.out.numel() * sizeof(std::uint16_t)) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    auto scratch = half_view(a.input, ctx.workspace);
    cast_.run_with_workspace(static_cast<aclrtStream>(ctx.stream), scratch_slot_.on(ctx), a.input, scratch);
    softmax_.execute(ctx, {scratch, a.out}, v);
  }
};

struct ascend_aclnn_softmax final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_softmax::publish(sdk::Registry &registry) {
  movement::register_strided<Contract, SoftmaxPlan>(registry, device, "ascend.aclnn.views.");
  const std::string id = std::string("pilot.ascend.softmax.0:") + Contract::hash;
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
         if (context.device.type() != device)
           return Support::No("wrong provider device");
         const bool bf16_last = args.input.dtype() == DataType::kBFloat16 &&
             args.input.ndim() <= 8 &&
             (attrs.dim == -1 || attrs.dim == static_cast<int64_t>(args.input.ndim()) - 1);
         if (!context.stream || (args.input.dtype() != DataType::kFloat32 && !bf16_last) ||
             args.input.dtype() != args.out.dtype() ||
             !args.out.numel() || !args.input.IsContiguous() || !args.out.IsContiguous() ||
             (args.out.data() && args.out.data() == args.input.data()))
           return Support::No("Ascend Softmax requires disjoint, nonempty contiguous FP32 or last-axis BF16 (rank <= 8) tensors on an explicit stream");
         return Support::Yes();
       },
       [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
         return std::make_unique<SoftmaxPlan>(args, attrs);
       }, device});
  auto mixed = sdk::source::make_provider<MixedSoftmax>("ascend.aclnn.softmax.fp32_fp16");
  mixed.device = device;
  registry.add_domain<Contract>(std::move(mixed));
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_softmax)
