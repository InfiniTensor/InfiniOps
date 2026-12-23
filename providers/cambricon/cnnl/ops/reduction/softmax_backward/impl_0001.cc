#include <infini/ops/contracts/softmax_backward.h>
#include "../../../common/runtime.h"

#include <limits>
#include <string>

namespace {
using namespace infini::ops;
namespace vendor = cambricon::cnnl;
using Contract = contracts::SoftmaxBackward;
constexpr auto device = Device::Type::kCambricon;

Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
  if (ctx.device.type() != device || !ctx.stream || a.grad_output.device() != ctx.device ||
      a.output.device() != ctx.device || a.grad_input.device() != ctx.device)
    return Support::No("CNNL SoftmaxBackward requires an explicit stream on its device");
  if (a.output.dtype() != DataType::kFloat32 || !a.output.IsContiguous() ||
      !a.grad_output.IsContiguous() || !a.grad_input.IsContiguous() ||
      a.output.numel() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return Support::No("CNNL SoftmaxBackward requires dense FP32 within int32 length");
  int ordinal = -1;
  vendor::check<true>(cnrtGetDevice(&ordinal) == cnrtSuccess, "cnrtGetDevice");
  if (ordinal < 0 || static_cast<std::size_t>(ordinal) != ctx.device.index())
    return Support::No("CNNL SoftmaxBackward requires its owning current device");
  return Support::Yes();
}

class SoftmaxBackward final : public sdk::Implementation<Contract> {
public:
  SoftmaxBackward(const Contract::Args &a, const Contract::Attrs &attrs) {
    if (!a.output.numel()) return;
    const auto rank = static_cast<int64_t>(a.output.ndim());
    const auto axis = attrs.dim < 0 ? attrs.dim + rank : attrs.dim;
    // Match the forward CNNL descriptor: [prefix, reduction, suffix].
    int64_t dims[] = {1, static_cast<int64_t>(a.output.size(axis)), 1};
    for (int64_t i = 0; i < rank; ++i) {
      if (i != axis) dims[i < axis ? 0 : 2] *= static_cast<int64_t>(a.output.size(i));
    }
    const int64_t strides[] = {dims[1] * dims[2], dims[2], 1};
    handle_ = vendor::create_handle<true>();
    desc_ = vendor::create_descriptor<true>(a.output.dtype(), 3, dims, strides);
  }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    if (!a.output.numel()) return;
    vendor::check<true>(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)) ==
                        CNNL_STATUS_SUCCESS, "cnnlSetQueue");
    vendor::check<true>(cnnlSoftmaxBackward(handle_.get(), CNNL_SOFTMAX_ACCURATE,
        CNNL_SOFTMAX_MODE_MEDIUM_DIMENSION, nullptr, desc_.get(), a.output.data(),
        desc_.get(), a.grad_output.data(), nullptr, desc_.get(),
        const_cast<void *>(a.grad_input.data())) == CNNL_STATUS_SUCCESS, "cnnlSoftmaxBackward");
  }

private:
  vendor::Handle handle_;
  vendor::Descriptor desc_;
};

void register_provider(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.softmax_backward:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<SoftmaxBackward>(args, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(cambricon_cnnl_softmax_backward, register_provider)
