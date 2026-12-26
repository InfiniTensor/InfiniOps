#include <infini/ops/contracts/addmm.h>
#include "../../../common/workspace.h"
#include "../../common/stream_binding.h"
#include "../common/first_query_guard.h"
#include "../common/status.h"

#include <aclnnop/aclnn_addmm.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <thread>

namespace {
using namespace infini::ops;
using Contract = contracts::Addmm;
using Binding = ascend::cann91::Binding;
using ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;
constexpr auto id = "ascend.aclnn.addmm.projection.bf16";
ascend::aclnn::FirstQueryGuard queries;

using Descriptor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
Descriptor describe(const Tensor &t) {
  const std::int64_t shape[] = {static_cast<std::int64_t>(t.size(0)),
                                t.ndim() == 2 ? static_cast<std::int64_t>(t.size(1)) : 1};
  const std::int64_t strides[] = {t.stride(0), t.ndim() == 2 ? t.stride(1) : 1};
  // A logical [K,N] view of an [N,K] allocation. Preserve both descriptions.
  const bool transposed = t.ndim() == 2 && strides[0] == 1 && strides[1] != 1;
  const std::int64_t storage[] = {transposed ? shape[1] : shape[0], transposed ? shape[0] : shape[1]};
  Descriptor d(aclCreateTensor(shape, t.ndim(), ACL_BF16, strides, 0, ACL_FORMAT_ND,
                               storage, t.ndim(), nullptr), aclDestroyTensor);
  if (!d) throw std::runtime_error("Addmm projection descriptor creation failed");
  return d;
}

bool dense(const Tensor &t) {
  return t.stride(1) == 1 && t.stride(0) == static_cast<std::ptrdiff_t>(t.size(1));
}

struct Resources {
  Descriptor bias, input, other, out;
  float one = 1.f;
  std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> unit{aclCreateScalar(&one, ACL_FLOAT),
                                                            aclDestroyScalar};
  aclOpExecutor *executor = nullptr;

  explicit Resources(const Contract::Args &a)
      : bias(describe(a.bias)), input(describe(a.input)), other(describe(a.other)), out(describe(a.out)) {
    if (!unit) throw std::runtime_error("Addmm projection scalar creation failed");
  }
};

class Projection final : public sdk::Implementation<Contract> {
  const Binding binding_;
  const std::thread::id worker_ = std::this_thread::get_id();
  std::unique_ptr<Resources> resources_;
  std::uint64_t bytes_ = 0;
  bool failed_ = false;

public:
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    queries.check();
    if (a.out.dtype() != DataType::kBFloat16 || v.full_fp32 || v.alpha != 1 || v.beta != 1)
      return Support::No("Addmm projection requires BF16 and unit coefficients");
    const auto m = a.input.size(0), k = a.input.size(1), n = a.out.size(1);
    // Qualify the measured projection envelope only. Larger reductions
    // (notably K=4304) can cost more with bias than Matmul followed by Add.
    if (!m || !k || !n || m > 4096 || n > 4304 || k > 4096 || k % 32 || n % 16 ||
        (m > 2048 && k > 1536) ||
        a.bias.ndim() != 1 || a.bias.size(0) != n || a.bias.stride(0) != 1 ||
        !dense(a.input) || !dense(a.out) || a.other.stride(0) != 1 ||
        a.other.stride(1) != static_cast<std::ptrdiff_t>(k))
      return Support::No("Addmm projection requires compact X, W.T, row bias and Y");
    std::uint32_t ignored = 0;
    aclmdlRICaptureStatus status{};
    aclmdlRI graph = nullptr;
    if (!Binding::current(ctx).owner ||
        aclrtGetStreamOverflowSwitch(ctx.stream, &ignored) != ACL_SUCCESS ||
        aclmdlRICaptureGetInfo(ctx.stream, &status, &graph) != ACL_SUCCESS ||
        status != ACL_MODEL_RI_CAPTURE_STATUS_NONE)
      return Support::No("Addmm projection requires an eager stream on its local Ascend910B2C context");
    return Support::Yes();
  }

  Projection(const Context &ctx, const Args &a)
      : binding_(Binding::require(ctx)), resources_(std::make_unique<Resources>(a)) {
    auto lock = queries.enter();
    auto &r = *resources_;
    const auto result = aclnnAddmmGetWorkspaceSize(r.bias.get(), r.input.get(), r.other.get(),
        r.unit.get(), r.unit.get(), r.out.get(), 0, &bytes_, &r.executor);
    if (result != ACL_SUCCESS && r.executor)
      queries.retire("Addmm projection query", result, resources_);
    check(result, "Addmm projection query");
    if (!r.executor) throw std::runtime_error("missing Addmm projection executor");
    const auto repeat = aclSetAclOpExecutorRepeatable(r.executor);
    if (repeat != ACL_SUCCESS) queries.retire("Addmm projection repeat", repeat, resources_);
  }

  ~Projection() override {
    aclrtContext old = nullptr;
    const bool restore = aclrtGetCurrentContext(&old) == ACL_SUCCESS && old;
    const bool entered = old == binding_.owner || aclrtSetCurrentContext(binding_.owner) == ACL_SUCCESS;
    if (!entered || aclDestroyAclOpExecutor(resources_->executor) != ACL_SUCCESS) {
      std::fputs("Addmm projection could not release the executor, retaining its resources\n", stderr);
      resources_.release();
    } else {
      resources_.reset();
    }
    if (entered && restore && old != binding_.owner && aclrtSetCurrentContext(old) != ACL_SUCCESS)
      std::fputs("Addmm projection failed to restore ACL context\n", stderr);
  }

  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }

  Support binding_support(const Context &ctx) const override {
    const auto b = Binding::current(ctx);
    if (worker_ != std::this_thread::get_id() || b.owner != binding_.owner ||
        b.stream != binding_.stream || b.stream_id != binding_.stream_id)
      return Support::No("Addmm projection requires its original worker, context and stream");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (failed_) throw std::runtime_error("failed Addmm projection plan");
    provider_detail::check_workspace(ctx, bytes_, 512, {&a.bias, &a.input, &a.other, &a.out});
    failed_ = true;
    auto &r = *resources_;
    auto bind = [&](const Descriptor &d, const Tensor &t, int slot) {
      auto *ptr = const_cast<void *>(t.data());
      check(aclSetRawTensorAddr(d.get(), ptr), "bind Addmm projection descriptor");
      check(slot < 0 ? aclSetOutputTensorAddr(r.executor, 0, d.get(), ptr)
                     : aclSetInputTensorAddr(r.executor, slot, d.get(), ptr),
            "bind Addmm projection slot");
    };
    bind(r.bias, a.bias, 0);
    bind(r.input, a.input, 1);
    bind(r.other, a.other, 2);
    bind(r.out, a.out, -1);
    check(aclnnAddmm(bytes_ ? ctx.workspace : nullptr, bytes_, r.executor, binding_.stream),
          "submit Addmm projection");
    failed_ = false;
  }
};

struct ascend_aclnn_addmm_projection final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_addmm_projection::publish(sdk::Registry &registry) {
  sdk::Provider<Contract> provider{id, Contract::hash, Projection::supports,
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<Projection>(ctx, args);
      }, device};
#ifdef INFINIOPS_PROJECTION_DOMAIN
  // Small projections can be dominated by host latency and long reductions
  // can regress on the vendor's bias tiling. Keep these explicit-only.
  auto large = provider;
  large.id += ".large";
  large.supports = [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &v) {
    auto status = Projection::supports(ctx, a, v);
    if (!status) return status;
    if (a.input.size(0) < 1024 || a.input.size(1) < 768 || a.input.size(1) > 1536 ||
        a.out.size(1) < 1024 || a.out.numel() < 2097152)
      return Support::No("Addmm projection domain requires a large output and a moderate reduction");
    return Support::Yes();
  };
  registry.add_domain<Contract>(std::move(large));
#endif
  registry.add_variant<Contract>(std::move(provider));
#ifdef INFINIOPS_PROJECTION_STANDALONE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_addmm_projection)
