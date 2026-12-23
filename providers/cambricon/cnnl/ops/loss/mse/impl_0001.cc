#include <infini/ops/contracts/mse.h>
#include "../../../common/runtime.h"
#include <limits>

namespace {
using namespace infini::ops;
using namespace cambricon;
using Contract = contracts::Mse;
constexpr auto device = Device::Type::kCambricon;

class MseKernel final : public sdk::Implementation<Contract> {
public:
  explicit MseKernel(const Contract::Args &a) {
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
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    cnnl::check<true>(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)) == CNNL_STATUS_SUCCESS, "cnnlSetQueue");
    auto out = const_cast<void *>(a.out.data());
    if (a.grad)
      cnnl::check<true>(cnnlMSELossBackward(handle_.get(), CNNL_MSE_LOSS_MEAN, input_.get(), a.input.data(),
          input_.get(), a.target.data(), scalar_.get(), a.grad->data(), input_.get(), out) == CNNL_STATUS_SUCCESS,
          "cnnlMSELossBackward");
    else
      cnnl::check<true>(cnnlMSELoss_v2(handle_.get(), CNNL_MSE_LOSS_MEAN, input_.get(), a.input.data(),
          input_.get(), a.target.data(), ctx.workspace, workspace_, scalar_.get(), out) == CNNL_STATUS_SUCCESS,
          "cnnlMSELoss_v2");
  }
private:
  cnnl::Handle handle_;
  cnnl::Descriptor input_, scalar_;
  std::size_t workspace_ = 0;
};

void register_mse(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.mse:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
      if (attrs.reduction != 1 || (a.input.dtype() != DataType::kFloat32 && a.input.dtype() != DataType::kBFloat16) ||
          !a.input.IsContiguous() || !a.target.IsContiguous() || !a.out.IsContiguous() ||
          (a.grad && !a.grad->IsContiguous()) || !a.input.numel() ||
          a.input.numel() > std::numeric_limits<int>::max())
        return Support::No("CNNL MSE supports nonempty contiguous FP32/BF16 mean only");
      int ordinal = -1;
      if (cnrtGetDevice(&ordinal) != cnrtSuccess || ordinal != ctx.device.index())
        return Support::No("CNNL MSE requires its owning device");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
      return std::make_unique<MseKernel>(a);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(cambricon_cnnl_mse, register_mse)

