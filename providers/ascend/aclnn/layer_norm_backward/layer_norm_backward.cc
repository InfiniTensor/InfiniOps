#include <infini/ops/contracts/layer_norm_backward.h>

#include "../../common/stream_binding.h"
#include "../common/first_query_guard.h"
#include "../common/status.h"
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_layer_norm_backward.h>

#include <cstdint>
#include <memory>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Op = contracts::LayerNormBackward;
using Binding = ascend::cann91::Binding;
using ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;
constexpr auto id = "ascend.aclnn.layer_norm_backward.direct";
constexpr std::size_t reservation = 32u << 20;
ascend::aclnn::FirstQueryGuard query_guard;

using TensorHandle = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
TensorHandle describe(const Tensor *t) {
  TensorHandle h(nullptr, aclDestroyTensor);
  if (!t) return h;
  const auto type = t->dtype() == DataType::kFloat32 ? ACL_FLOAT :
                    t->dtype() == DataType::kFloat16 ? ACL_FLOAT16 : ACL_BF16;
  std::int64_t shape[3], stride[3], span = 1;
  for (auto i = t->ndim(); i-- > 0;) {
    shape[i] = t->size(i);
    stride[i] = span;
    span *= shape[i];
  }
  h.reset(aclCreateTensor(shape, t->ndim(), type, stride, 0, ACL_FORMAT_ND,
                          shape, t->ndim(), const_cast<void *>(t->data())));
  if (!h) throw std::runtime_error("LayerNorm backward descriptor creation failed");
  return h;
}

struct Descriptors {
  TensorHandle dy, x, mean, rstd, w, dx, dw, db;
  std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> axis{nullptr, aclDestroyIntArray};
  std::unique_ptr<aclBoolArray, decltype(&aclDestroyBoolArray)> mask{nullptr, aclDestroyBoolArray};

  explicit Descriptors(const Op::Args &a)
      : dy(describe(&a.grad_out)), x(describe(&a.input)), mean(describe(&a.mean)),
        rstd(describe(&a.rstd)), w(describe(a.weight ? &*a.weight : nullptr)),
        dx(describe(a.grad_input ? &*a.grad_input : nullptr)),
        dw(describe(a.grad_weight ? &*a.grad_weight : nullptr)),
        db(describe(a.grad_bias ? &*a.grad_bias : nullptr)) {
    const std::int64_t width = a.input.size(-1);
    bool requested[] = {bool(dx), bool(dw), bool(db)};
    axis.reset(aclCreateIntArray(&width, 1));
    mask.reset(aclCreateBoolArray(requested, 3));
    if (!axis || !mask) throw std::runtime_error("LayerNorm backward metadata allocation failed");
  }

  void release() noexcept {
    dy.release(); x.release(); mean.release(); rstd.release(); w.release();
    dx.release(); dw.release(); db.release(); axis.release(); mask.release();
  }
};

class Direct final : public sdk::Implementation<Op> {
  const aclrtContext owner_;
  const bool empty_;

public:
  Direct(const Context &ctx, const Args &a)
      : owner_(Binding::require(ctx).owner),
        empty_(!a.grad_input && !a.grad_weight && !a.grad_bias) {}

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    query_guard.check();
    std::uint32_t ignored = 0;
    aclmdlRICaptureStatus status{};
    aclmdlRI graph = nullptr;
    if (!Binding::current(ctx).owner ||
        aclrtGetStreamOverflowSwitch(ctx.stream, &ignored) != ACL_SUCCESS ||
        aclmdlRICaptureGetInfo(ctx.stream, &status, &graph) != ACL_SUCCESS ||
        status != ACL_MODEL_RI_CAPTURE_STATUS_NONE)
      return Support::No("LayerNorm backward requires an eager local Ascend910B2C stream");

    // Bound the contiguous prefix product before building signed ND descriptors.
    if (a.input.size(-1) > 4096) return Support::No("LayerNorm width exceeds 4096");
    std::size_t rows = 1;
    for (std::size_t i = 0; i + 1 < a.input.ndim(); ++i) {
      if (!a.input.size(i) || a.input.size(i) > 8192 / rows)
        return Support::No("LayerNorm row count exceeds 8192");
      rows *= a.input.size(i);
    }
    if (rows * a.input.size(-1) > (8u << 20))
      return Support::No("LayerNorm backward exceeds the qualified input size");
    const auto ws = reinterpret_cast<std::uintptr_t>(ctx.workspace);
    const bool scratch = ws && (a.grad_input || a.grad_weight || a.grad_bias);
    if (scratch && (ws % 256 || ws > UINTPTR_MAX - reservation))
      return Support::No("LayerNorm backward needs aligned scratch");
    bool valid = true;
    Op::visit_tensors(a, [&](const char *, const Tensor &t, const char *) {
      const auto ptr = reinterpret_cast<std::uintptr_t>(t.data());
      const auto bytes = t.numel() * t.element_size();
      if (ptr % t.element_size() || ptr > UINTPTR_MAX - bytes ||
          (scratch && ptr && ptr < ws + reservation && ws < ptr + bytes))
        valid = false;
    });
    return valid ? Support::Yes() : Support::No("LayerNorm storage misaligned or overlaps scratch");
  }

  std::size_t workspace_size_in_bytes() const override { return empty_ ? 0 : reservation; }

  Support binding_support(const Context &ctx) const override {
    return Binding::current(ctx).owner == owner_ ? Support::Yes()
        : Support::No("LayerNorm backward requires its original ACL context");
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (empty_) return;
    // Saved statistics remain FP32. Do not cache user addresses or one-shot executors.
    Descriptors d(a);
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    auto guard = query_guard.enter();
    auto rc = aclnnLayerNormBackwardGetWorkspaceSize(
        d.dy.get(), d.x.get(), d.axis.get(), d.mean.get(), d.rstd.get(), d.w.get(),
        nullptr, d.mask.get(), d.dx.get(), d.dw.get(), d.db.get(), &bytes, &executor);
    if (rc != ACL_SUCCESS && executor) query_guard.retire("LayerNorm backward query", rc, d);
    check(rc, "LayerNorm backward query");
    if (!executor) throw std::runtime_error("missing LayerNorm backward executor");
    if (bytes > reservation)
      query_guard.retire_prepared("LayerNorm backward workspace exceeded pinned bound", d);
    rc = aclnnLayerNormBackward(ctx.workspace, bytes, executor, ctx.stream);
    if (rc != ACL_SUCCESS) query_guard.retire_submission("LayerNorm backward", rc, d);
  }
};

struct ascend_aclnn_layer_norm_backward final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_layer_norm_backward::publish(sdk::Registry &registry) {
  registry.add_variant<Op>({id, Op::hash, Direct::supports,
      [](const Context &ctx, const Op::Args &a, const Op::Attrs &) {
        return std::make_unique<Direct>(ctx, a);
      }, device});
#ifdef INFINIOPS_LN_BACKWARD_STANDALONE
  registry.set_default<Op>(device, id);
#endif
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_layer_norm_backward)
