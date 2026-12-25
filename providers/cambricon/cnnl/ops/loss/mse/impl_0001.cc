#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/mse.h>
#include "../../../common/runtime.h"
#include <limits>

namespace {
using namespace infini::ops;
using namespace cambricon;
using Op = contracts::Mse;
constexpr auto device = Device::Type::kCambricon;

struct Impl final : sdk::Implementation<Op> {
  static std::string provider_id() { return std::string("cambricon.cnnl.mse:").append(Op::hash); }

  static Support supports(const Context &ctx, const Args &a, const Attrs &attrs) {
    if ((attrs.reduction != 1 && attrs.reduction != 2) || (a.input.dtype() != DataType::kFloat32 && a.input.dtype() != DataType::kBFloat16) ||
        !a.input.IsContiguous() || !a.target.IsContiguous() || !a.out.IsContiguous() ||
        (a.grad && !a.grad->IsContiguous()) || !a.input.numel() ||
        a.input.numel() > std::numeric_limits<int>::max())
      return Support::No("CNNL MSE supports nonempty contiguous FP32/BF16 mean or sum");
    int ordinal = -1;
    if (cnrtGetDevice(&ordinal) != cnrtSuccess || ordinal != ctx.device.index())
      return Support::No("CNNL MSE requires its owning device");
    return Support::Yes();
  }

  Impl(const Context &, const Args &a, const Attrs &) {
    const auto n = static_cast<std::int64_t>(a.input.numel());
    const std::int64_t one = 1;
    handle_ = cnnl::create_handle<true>();
    input_ = cnnl::create_descriptor<true>(a.input.dtype(), 1, &n, &one);
    scalar_ = cnnl::create_descriptor<true>(a.input.dtype(), 1, &one, &one);
    if (!a.grad)
      cnnl::check<true>(cnnlGetMSELossWorkspaceSize(handle_.get(), input_.get(), &workspace_) == CNNL_STATUS_SUCCESS,
                        "cnnlGetMSELossWorkspaceSize");
  }
  std::size_t workspace_size_in_bytes() const override { return workspace_; }
  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    const auto reduction = attrs.reduction == 1 ? CNNL_MSE_LOSS_MEAN : CNNL_MSE_LOSS_SUM;
    cnnl::check<true>(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)) == CNNL_STATUS_SUCCESS, "cnnlSetQueue");
    auto out = const_cast<void *>(a.out.data());
    if (a.grad)
      cnnl::check<true>(cnnlMSELossBackward(handle_.get(), reduction, input_.get(), a.input.data(),
          input_.get(), a.target.data(), scalar_.get(), a.grad->data(), input_.get(), out) == CNNL_STATUS_SUCCESS,
          "cnnlMSELossBackward");
    else
      cnnl::check<true>(cnnlMSELoss_v2(handle_.get(), reduction, input_.get(), a.input.data(),
          input_.get(), a.target.data(), ctx.workspace, workspace_, scalar_.get(), out) == CNNL_STATUS_SUCCESS,
          "cnnlMSELoss_v2");
  }
private:
  cnnl::Handle handle_;
  cnnl::Descriptor input_, scalar_;
  std::size_t workspace_ = 0;
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Impl)
