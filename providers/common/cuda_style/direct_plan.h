#pragma once
#include <infini/ops/provider_sdk.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace infini::ops::cuda_style {
// For single-launch, workspace-free kernels. The plan owns prepared
// parameters only. Bind every tensor and the caller stream on each run.
template <class Submission, class Backend>
class DirectPlan final : public sdk::Implementation<typename Submission::Contract> {
  using Contract = typename Submission::Contract;
  Submission submission_;

  static void check() {
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

public:
  explicit DirectPlan(const Context &ctx) : submission_(ctx) {}
  bool capture_safe() const override { return true; }
  void execute(const Context &ctx, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    check();
    submission_.run(static_cast<typename Backend::Stream>(ctx.stream), args, attrs);
    check();
  }
};

template <class Submission, class Backend, class OwnsStream>
void register_direct(sdk::Registry &registry, const char *id, OwnsStream owns_stream) {
  using Contract = typename Submission::Contract;
  constexpr auto device = Backend::kDeviceType;
  registry.add<Contract>({
      id, Contract::hash,
      [owns_stream](const Context &ctx, const typename Contract::Args &args,
                    const typename Contract::Attrs &attrs) {
        if (!owns_stream(ctx))
          return Support::No("current device or stream does not match the execution context");
        return Submission::supports(args, attrs);
      },
      [](const Context &ctx, const typename Contract::Args &, const typename Contract::Attrs &) {
        return std::make_unique<DirectPlan<Submission, Backend>>(ctx);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace infini::ops::cuda_style
