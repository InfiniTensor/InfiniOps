#include <infini/ops/contracts/silu_and_mul.h>
#include <infini/ops/contracts/silu_and_mul_backward.h>

#include "../../common/stream_binding.h"
#include "../common/first_query_guard.h"
#include "../common/status.h"
#include <aclnn/acl_meta.h>
#include <aclnnop/aclnn_swi_glu.h>
#include <aclnnop/aclnn_swi_glu_grad.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace infini::ops;
using Forward = contracts::SiluAndMul;
using Backward = contracts::SiluAndMulBackward;
using Binding = ascend::cann91::Binding;
using ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;
// The qualified CANN build requests a 16 MiB system workspace for contiguous ND.
// Reserve it through Plan before creating a one-shot executor. Recheck every query.
constexpr std::size_t workspace_bytes = 16u << 20;
ascend::aclnn::FirstQueryGuard query_guard;

bool valid_stream(const Context &ctx) {
  std::uint32_t ignored = 0;
  aclmdlRICaptureStatus status{};
  aclmdlRI graph = nullptr;
  // StreamGetId alone also succeeds for a different context on the same card.
  return Binding::current(ctx).owner &&
         aclrtGetStreamOverflowSwitch(ctx.stream, &ignored) == ACL_SUCCESS &&
         aclmdlRICaptureGetInfo(ctx.stream, &status, &graph) == ACL_SUCCESS &&
         status == ACL_MODEL_RI_CAPTURE_STATUS_NONE;
}

bool valid_tensor(const Context &ctx, const Tensor &t) {
  if (t.device() != ctx.device || !detail::has_matching_strides(t)) return false;
  constexpr std::size_t max_elements = std::numeric_limits<std::int32_t>::max() / 4;
  std::size_t count = 1;
  for (auto extent : t.shape()) {
    if (extent > max_elements || (extent && count > max_elements / extent)) return false;
    count *= extent;
  }
  if (count == 0) return true;
  if (t.numel() != count) return false;
  if (!t.IsContiguous() &&
      (t.ndim() != 2 || t.stride(1) != 1 || t.stride(0) < 0 ||
       static_cast<std::size_t>(t.stride(0)) < t.size(1))) return false;
  const auto ptr = reinterpret_cast<std::uintptr_t>(t.data());
  std::size_t bytes = 0;
  if (!rules::unary_detail::byte_span(t, bytes)) return false;
  if (ptr % t.element_size() || ptr > UINTPTR_MAX - bytes) return false;
  if (ctx.workspace) {
    const auto ws = reinterpret_cast<std::uintptr_t>(ctx.workspace);
    if (ws % 256 || ws > UINTPTR_MAX - workspace_bytes ||
        (ptr && ptr < ws + workspace_bytes && ws < ptr + bytes)) return false;
  }
  return true;
}

using TensorHandle = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
TensorHandle describe(const Tensor &t, bool by_row, std::size_t row) {
  const auto dtype = t.dtype() == DataType::kFloat32 ? ACL_FLOAT :
                     t.dtype() == DataType::kFloat16 ? ACL_FLOAT16 : ACL_BF16;
  const auto width = static_cast<std::int64_t>(t.size(-1));
  const std::int64_t shape[] = {by_row ? 1 : static_cast<std::int64_t>(t.numel()) / width, width};
  auto *address = static_cast<char *>(const_cast<void *>(t.data()));
  if (by_row) address += row * t.stride(0) * t.element_size();
  const std::int64_t strides[] = {width, 1};
  TensorHandle result(aclCreateTensor(shape, 2, dtype, strides, 0, ACL_FORMAT_ND,
                                      shape, 2, address), aclDestroyTensor);
  if (!result) throw std::runtime_error("SwiGLU descriptor creation failed");
  return result;
}

struct Descriptors {
  TensorHandle x, out, dy;
  void release() noexcept {
    x.release();
    out.release();
    dy.release();
  }
};

template<class Op>
class SwiGlu final : public sdk::Implementation<Op> {
  using Args = typename Op::Args;
  using Attrs = typename Op::Attrs;
  static constexpr bool backward = std::is_same_v<Op, Backward>;
  const aclrtContext owner_;
  const bool empty_;
  const bool by_row_;

  static const Tensor &output(const Args &a) {
    if constexpr (backward) return a.grad_input;
    else return a.out;
  }

  static bool padded(const Args &a) {
    if constexpr (backward)
      if (!a.grad_output.IsContiguous()) return true;
    return !a.input.IsContiguous() || !output(a).IsContiguous();
  }

public:
  SwiGlu(const Context &ctx, const Args &a)
      : owner_(Binding::require(ctx).owner), empty_(!a.input.numel()),
        by_row_(!empty_ && padded(a)) {}

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    query_guard.check();
    const auto dtype = a.input.dtype();
    if ((dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) ||
        !valid_tensor(ctx, a.input) || !valid_tensor(ctx, output(a)))
      return Support::No("SwiGLU needs bounded contiguous or row-padded FP32/FP16/BF16 tensors and separate aligned workspace");
    if constexpr (backward)
      if (!valid_tensor(ctx, a.grad_output)) return Support::No("SwiGLU needs contiguous or row-padded grad_output");
    if (!valid_stream(ctx)) return Support::No("SwiGLU requires a local eager Ascend910B2C stream");
    return Support::Yes();
  }

  std::size_t workspace_size_in_bytes() const override { return empty_ ? 0 : workspace_bytes; }

  Support binding_support(const Context &ctx) const override {
    if (Binding::current(ctx).owner != owner_)
      return Support::No("SwiGLU plan requires its original ACL context");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (empty_) return;
    // On this CANN release both kernels ignore output row padding. Present
    // dense rows individually, reusing workspace in submission order.
    const auto calls = by_row_ ? a.input.size(0) : 1;
    for (std::size_t i = 0; i < calls; ++i) submit(ctx, a, i);
  }

private:
  void submit(const Context &ctx, const Args &a, std::size_t row) const {
    // Use fresh descriptors for every binding. No executor, stream or user
    // address survives a successful submission. The caller orders stream moves.
    Descriptors d{describe(a.input, by_row_, row), describe(output(a), by_row_, row),
                  {nullptr, aclDestroyTensor}};
    if constexpr (backward) d.dy = describe(a.grad_output, by_row_, row);
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    auto guard = query_guard.enter();
    aclnnStatus status;
    if constexpr (backward)
      status = aclnnSwiGluGradGetWorkspaceSize(d.dy.get(), d.x.get(), -1, d.out.get(), &bytes, &executor);
    else
      status = aclnnSwiGluGetWorkspaceSize(d.x.get(), -1, d.out.get(), &bytes, &executor);
    if (status != ACL_SUCCESS && executor) query_guard.retire("SwiGLU query", status, d);
    check(status, "SwiGLU workspace query");
    if (!executor) throw std::runtime_error("missing SwiGLU executor");
    if (bytes > workspace_bytes) query_guard.retire_prepared("SwiGLU workspace exceeded pinned bound", d);
    if constexpr (backward)
      status = aclnnSwiGluGrad(ctx.workspace, bytes, executor, ctx.stream);
    else
      status = aclnnSwiGlu(ctx.workspace, bytes, executor, ctx.stream);
    if (status != ACL_SUCCESS) query_guard.retire_submission("SwiGLU submission", status, d);
  }
};

template<class Op>
sdk::Provider<Op> provider(const char *name) {
  return {name, Op::hash, SwiGlu<Op>::supports,
          [](const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) {
            return std::make_unique<SwiGlu<Op>>(ctx, a);
          }, device};
}

struct ascend_aclnn_swiglu final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_swiglu::publish(sdk::Registry &registry) {
  constexpr auto id = "ascend.aclnn.swiglu";
  registry.add_variant<Forward>(provider<Forward>(id));
#ifdef INFINIOPS_SWIGLU_FORWARD_DEFAULT
  registry.set_default<Forward>(device, id);
#endif
  registry.add<Backward>(provider<Backward>("ascend.aclnn.swiglu_grad"));
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_swiglu)
