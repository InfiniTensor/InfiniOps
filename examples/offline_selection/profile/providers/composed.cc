#include <infini/ops/contracts/add.h>
#include <infini/ops/contracts/fused_add_rms_norm.h>
#include <infini/ops/contracts/rms_norm.h>
#include <cuda_runtime_api.h>

namespace {
using namespace infini::ops;
using Parent = contracts::FusedAddRmsNorm;
using Add = contracts::Add;
using Norm = contracts::RmsNorm;

struct Bindings {
  Tensor x, residual, tmp;
  Add::Args add;
  Norm::Args norm;

  static Tensor matrix(const Tensor &t) {
    return Tensor(const_cast<void *>(t.data()), {t.numel()/t.size(-1), t.size(-1)},
                  t.dtype(), t.device());
  }
  Bindings(const Parent::Args &a, void *scratch)
      : x(matrix(a.input)), residual(matrix(a.residual)),
        tmp(scratch, x.shape(), x.dtype(), x.device()),
        add{x, residual, tmp}, norm{tmp, *a.weight, x} {}
};

class Composed final : public sdk::Kernel<Parent> {
  size_t bytes_;
  sdk::Plan<Add> add_;
  sdk::Plan<Norm> norm_;
public:
  Composed(const sdk::Registry &reg, const Context &ctx, const Bindings &b,
           const Parent::Attrs &attrs)
      : bytes_(b.tmp.numel()*sizeof(float)),
        add_(reg.prepare<Add>(ctx, b.add, {1.})),
        norm_(reg.prepare<Norm>(ctx, b.norm, {attrs.epsilon})) {
    if (add_.workspace_size_in_bytes() || norm_.workspace_size_in_bytes())
      throw std::invalid_argument("requires workspace-free children");
  }
  size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return add_.capture_safe() && norm_.capture_safe(); }
  void execute(const Context &ctx, const Parent::Args &a, const Parent::Attrs &) override {
    Bindings b(a, ctx.workspace);
    for (const Tensor *t : {&b.x, &b.residual, &b.norm.weight}) {
      auto valid = rules::unary_detail::validate_storage(
          *t, b.tmp, true, rules::unary_detail::Aliasing::Disjoint);
      if (!valid) throw std::invalid_argument(valid.reason);
    }
    add_.validate_execution(ctx, b.add);
    norm_.validate_execution(ctx, b.norm);
    add_.run(ctx, b.add);
    norm_.run(ctx, b.norm);
    auto status = cudaMemcpyAsync(const_cast<void *>(b.residual.data()), ctx.workspace,
                                  bytes_, cudaMemcpyDeviceToDevice,
                                  static_cast<cudaStream_t>(ctx.stream));
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};

void register_composed(sdk::Registry &reg) {
  reg.add_composed<Parent>("example.cuda.composed_rms", Device::Type::kNvidia,
      [](const Context &ctx, const Parent::Args &a, const Parent::Attrs &) {
        if (ctx.device.type()!=Device::Type::kNvidia || !a.weight ||
            a.input.dtype()!=DataType::kFloat32 || !a.input.numel() ||
            !a.input.IsContiguous() || !a.residual.IsContiguous() ||
            !a.weight->IsContiguous() || a.weight->stride(0)!=1)
          return Support::No("requires nonempty contiguous weighted FP32");
        return Support::Yes();
      },
      [](const sdk::Registry &r, const Context &c, const Parent::Args &a,
         const Parent::Attrs &attrs) {
        Bindings b(a, nullptr);
        auto ok = r.can_prepare<Add>(c, b.add, {1.});
        return ok ? r.can_prepare<Norm>(c, b.norm, {attrs.epsilon}) : ok;
      },
      [](const sdk::Registry &r, const Context &c, const Parent::Args &a,
         const Parent::Attrs &attrs) {
        return std::make_unique<Composed>(r, c, Bindings(a, nullptr), attrs);
      });
}
} // namespace
struct example_cuda_composed_rms final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_composed(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, example_cuda_composed_rms)
