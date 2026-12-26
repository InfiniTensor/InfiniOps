#include "../common/runtime.h"
#include "../common/workspace.h"
#include <infini/ops/contracts/rms_norm_with_stats.h>
#include <infini/rt/extensions.h>

#include <algorithm>
#include <limits>
#include <string>

namespace {
using namespace infini::ops;
namespace lib = infini::ops::cambricon::cnnl;
namespace runtime = infini::rt::runtime;
using Op = contracts::RmsNormWithStats;
constexpr auto device = Device::Type::kCambricon;

void check(cnnlStatus_t status, const char *api) {
  if (status != CNNL_STATUS_SUCCESS)
    throw std::runtime_error(std::string(api) + ": " + cnnlGetErrorString(status));
}

Support eligible(const Context &ctx, const Op::Args &a, const Op::Attrs &) {
  if (ctx.device.type() != device || !ctx.stream || !a.x.IsContiguous() ||
      !a.w.IsContiguous() || !a.y.IsContiguous() || !a.r.IsContiguous() ||
      a.x.numel() > std::numeric_limits<int>::max())
    return Support::No("CNNL RMSNorm requires dense tensors within INT_MAX and an explicit queue");
  const auto owner = runtime::CurrentGraphContext(static_cast<cnrtQueue_t>(ctx.stream));
  if (!owner.valid() || owner.scope != runtime::GraphContext::Scope::Native ||
      owner.device != ctx.device)
    return Support::No("CNNL RMSNorm requires a queue owned by the active MLU context");
  int major, minor, patch;
  cnnlGetLibVersion(&major, &minor, &patch);
  if (major != 2 || minor != 2 || patch != 14)
    return Support::No("CNNL RMSNorm requires CNNL 2.2.14");
  return Support::Yes();
}

class Forward final : public sdk::Implementation<Op> {
  lib::Handle handle_ = lib::create_handle<true>();
  lib::Descriptor matrix_, weight_, stats_;
  std::unique_ptr<std::remove_pointer_t<cnnlNormDescriptor_t>, decltype(&cnnlDestroyNormDesc)>
      norm_{nullptr, cnnlDestroyNormDesc};
  std::unique_ptr<std::remove_pointer_t<cnnlOpTensorDescriptor_t>, decltype(&cnnlDestroyOpTensorDescriptor)>
      mul_{nullptr, cnnlDestroyOpTensorDescriptor};
  std::size_t intermediate_ = 0, scratch_ = 0;
  void *context_;

  void bind(const Context &ctx) {
    check(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)), "cnnlSetQueue");
  }

public:
  Forward(const Context &ctx, const Args &a, const Attrs &v)
      : context_(runtime::CurrentGraphContext(static_cast<cnrtQueue_t>(ctx.stream)).context) {
    bind(ctx);
    const std::int64_t shape[] = {std::int64_t(a.x.size(0)), std::int64_t(a.x.size(1))};
    const std::int64_t stride[] = {shape[1], 1};
    matrix_ = lib::create_descriptor<true>(a.x.dtype(), 2, shape, stride);
    weight_ = lib::create_descriptor<true>(a.w.dtype(), 1, shape + 1, stride + 1);
    stats_ = lib::create_descriptor<true>(a.r.dtype(), 1, shape, stride + 1);

    cnnlNormDescriptor_t norm = nullptr;
    check(cnnlCreateNormDesc(&norm), "cnnlCreateNormDesc");
    norm_.reset(norm);
    const bool reduced = false;
    const float center = v.mode ? 1.f : 0.f;
    check(cnnlSetNormDescAttr(norm, CNNL_NORM_DESC_ALLOW_REDUCED_PRECISION,
                              &reduced, sizeof(reduced)), "RMSNorm precision");
    check(cnnlSetNormDescAttr(norm, CNNL_NORM_DESC_CENTERED_GAMMA,
                              &center, sizeof(center)), "RMSNorm centered gamma");
    check(cnnlGetRmsNormOpWorkspaceSize(handle_.get(), 1, matrix_.get(), &scratch_),
          "cnnlGetRmsNormOpWorkspaceSize");
    if (v.mode) return;

    // A weighted CNNL forward rounds only after scaling. STD needs an
    // observable BF16 boundary before the weight, even for dense rows.
    cnnlOpTensorDescriptor_t mul = nullptr;
    check(cnnlCreateOpTensorDescriptor(&mul), "cnnlCreateOpTensorDescriptor");
    mul_.reset(mul);
    check(cnnlSetOpTensorDescriptor(mul, CNNL_OP_TENSOR_MUL, CNNL_DTYPE_FLOAT,
                                    CNNL_PROPAGATE_NAN), "cnnlSetOpTensorDescriptor");
    std::size_t bytes = 0;
    check(cnnlGetOpTensorWorkspaceSize(handle_.get(), matrix_.get(), weight_.get(),
                                       matrix_.get(), &bytes), "cnnlGetOpTensorWorkspaceSize");
    scratch_ = std::max(scratch_, bytes);
    intermediate_ = (a.y.numel() * a.y.element_size() + 255) & ~std::size_t(255);
    if (scratch_ > std::numeric_limits<std::size_t>::max() - intermediate_)
      throw std::overflow_error("CNNL RMSNorm workspace");
  }

  std::size_t workspace_size_in_bytes() const override { return intermediate_ + scratch_; }

  Support binding_support(const Context &ctx) const override {
    if (!ctx.stream || runtime::CurrentGraphContext(static_cast<cnrtQueue_t>(ctx.stream)).context != context_)
      return Support::No("CNNL RMSNorm plan context changed");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    lib::check_workspace(ctx, workspace_size_in_bytes(), {&a.x, &a.w, &a.y, &a.r});
    bind(ctx);
    auto *scratch = scratch_ ? static_cast<char *>(ctx.workspace) + intermediate_ : nullptr;
    auto *out = const_cast<void *>(a.y.data());
    auto *activation = mul_ ? ctx.workspace : out;
    check(cnnlRmsNormForward_v2(handle_.get(), 1, v.eps, norm_.get(), matrix_.get(),
                                a.x.data(), weight_.get(), mul_ ? nullptr : a.w.data(),
                                nullptr, scratch, scratch_, matrix_.get(), activation,
                                stats_.get(), const_cast<void *>(a.r.data())),
          "cnnlRmsNormForward_v2");
    if (mul_) {
      constexpr float one = 1.f, zero = 0.f;
      check(cnnlOpTensor(handle_.get(), mul_.get(), &one, matrix_.get(), activation,
                         &one, weight_.get(), a.w.data(), scratch, scratch_, &zero,
                         matrix_.get(), out), "cnnlOpTensor");
    }
  }
};

struct CambriconCnnlRmsStats {
  static void publish(sdk::Registry &registry);
};

void CambriconCnnlRmsStats::publish(sdk::Registry &registry) {
  registry.add_variant<Op>({"cambricon.cnnl.rms_norm_with_stats", Op::hash, eligible,
                            [](const Context &ctx, const Op::Args &a, const Op::Attrs &v) {
                              return std::make_unique<Forward>(ctx, a, v);
                            }, device});
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, CambriconCnnlRmsStats)
