#include <infini/ops/contracts/masked_fill_scalar.h>
#include "../common/runtime.h"
#include "../common/workspace.h"

#include <array>
#include <cmath>
#include <limits>
#include <string>

namespace {
using namespace infini::ops;
namespace vendor = cambricon::cnnl;
using Contract = contracts::MaskedFillScalar;
constexpr auto device = Device::Type::kCambricon;

Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  if (ctx.device.type() != device || !ctx.stream || a.input.device() != ctx.device ||
      a.mask.device() != ctx.device || a.out.device() != ctx.device)
    return Support::No("CNNL MaskedFill requires an explicit stream on its device");
  if (a.input.dtype() != DataType::kFloat32 || a.out.ndim() > CNNL_DIM_MAX ||
      !a.input.IsContiguous() || !a.mask.IsContiguous() || !a.out.IsContiguous() ||
      a.out.numel() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return Support::No("CNNL MaskedFill requires dense FP32, a dense bool mask and CNNL rank and size limits");
  if (std::isfinite(attrs.value) && std::abs(attrs.value) > std::numeric_limits<float>::max())
    return Support::No("CNNL MaskedFill scalar is outside FP32 range");
  int ordinal = -1;
  vendor::check<true>(cnrtGetDevice(&ordinal) == cnrtSuccess, "cnrtGetDevice");
  if (ordinal < 0 || static_cast<std::size_t>(ordinal) != ctx.device.index())
    return Support::No("CNNL MaskedFill requires its owning current device");
  return Support::Yes();
}

vendor::Descriptor descriptor(const Tensor &t) {
  // CNNL represents scalars as one-element vectors. Canonicalize singleton
  // strides as they carry no information for a dense operand.
  std::array<int64_t, CNNL_DIM_MAX> dims{1}, strides{1};
  int64_t span = 1;
  for (auto i = t.ndim(); i-- > 0;) {
    dims[i] = static_cast<int64_t>(t.size(i));
    strides[i] = span;
    span *= dims[i];
  }
  return vendor::create_descriptor<true>(t.dtype(), t.ndim() ? static_cast<int>(t.ndim()) : 1,
                                          dims.data(), strides.data());
}

class MaskedFill final : public sdk::Kernel<Contract> {
public:
  MaskedFill(const Contract::Args &a, const Contract::Attrs &attrs)
      : value_(static_cast<float>(attrs.value)) {
    if (!a.out.numel()) return;
    handle_ = vendor::create_handle<true>();
    input_ = descriptor(a.input);
    mask_ = descriptor(a.mask);
    output_ = descriptor(a.out);
    // CNNL_MASKED_FILL_HOST requires a rank-zero host descriptor. The
    // pointer mode must be selected before setting a zero-dimensional shape.
    cnnlTensorDescriptor_t raw = nullptr;
    const auto status = cnnlCreateTensorDescriptor(&raw);
    vendor::check<true>(status == CNNL_STATUS_SUCCESS && raw, "cnnlCreateTensorDescriptor");
    scalar_.reset(raw);
    vendor::check<true>(cnnlSetTensorDescriptorPointerMode(scalar_.get(), CNNL_POINTER_MODE_HOST) ==
                        CNNL_STATUS_SUCCESS, "cnnlSetTensorDescriptorPointerMode");
    vendor::check<true>(cnnlSetTensorDescriptor_v2(scalar_.get(), CNNL_LAYOUT_ARRAY, CNNL_DTYPE_FLOAT,
                        0, nullptr) == CNNL_STATUS_SUCCESS, "cnnlSetTensorDescriptor_v2");
    vendor::check<true>(cnnlGetMaskedWorkspaceSize(handle_.get(), CNNL_MASKED_FILL_HOST,
        input_.get(), mask_.get(), scalar_.get(), output_.get(), &scratch_) == CNNL_STATUS_SUCCESS,
        "cnnlGetMaskedWorkspaceSize");

    // A plan may be rebound from distinct storage to an exact input alias.
    // CNNL does not promise in-place safety. Reserve stream-owned staging.
    constexpr std::size_t alignment = 256;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (scratch_ > limit - (alignment - 1)) throw std::overflow_error("CNNL MaskedFill scratch");
    offset_ = (scratch_ + alignment - 1) & ~(alignment - 1);
    if (a.out.numel() > (limit - offset_) / sizeof(float))
      throw std::overflow_error("CNNL MaskedFill output");
    total_ = offset_ + a.out.numel() * sizeof(float);
  }

  std::size_t workspace_size_in_bytes() const override { return total_; }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    if (!a.out.numel()) return;
    vendor::check_workspace(ctx, total_, {&a.input, &a.mask, &a.out});
    auto stream = static_cast<cnrtQueue_t>(ctx.stream);
    vendor::check<true>(cnnlSetQueue(handle_.get(), stream) == CNNL_STATUS_SUCCESS, "cnnlSetQueue");
    auto *out = const_cast<void *>(a.out.data());
    const bool alias = out == a.input.data();
    auto *target = alias ? static_cast<char *>(ctx.workspace) + offset_ : out;
    vendor::check<true>(cnnlMasked_v5(handle_.get(), CNNL_MASKED_FILL_HOST, input_.get(),
        a.input.data(), mask_.get(), a.mask.data(), scalar_.get(), &value_,
        scratch_ ? ctx.workspace : nullptr, scratch_, output_.get(), target, nullptr) ==
        CNNL_STATUS_SUCCESS, "cnnlMasked_v5");
    if (alias)
      vendor::check<true>(cnrtMemcpyAsync(out, target, total_ - offset_, stream, cnrtMemcpyDevToDev) ==
                          cnrtSuccess, "CNNL MaskedFill copy back");
  }

private:
  const float value_;
  vendor::Handle handle_;
  vendor::Descriptor input_, mask_, scalar_, output_;
  std::size_t scratch_ = 0, offset_ = 0, total_ = 0;
};

void register_provider(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.masked_fill_scalar:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<MaskedFill>(args, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(cambricon_cnnl_masked_fill_scalar, register_provider)
