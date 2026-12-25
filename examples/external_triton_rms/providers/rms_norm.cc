#include "cuda_aot.h"
#include "rms_norm_bundle.h"

#include <infini/ops/contracts/rms_norm.h>

#include <cstdint>
#include <limits>
#include <memory>

namespace {
using namespace infini::ops;
using namespace external_triton_rms;
using Contract = contracts::RmsNorm;

using triton_cuda_aot::Binding;

class TritonRms final : public sdk::Kernel<Contract> {
public:
  explicit TritonRms(Binding binding) : binding_(binding) {}
  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (!args.input.numel())
      return;
    auto x = reinterpret_cast<CUdeviceptr>(args.input.data());
    auto weight = reinterpret_cast<CUdeviceptr>(args.weight.data());
    auto out = reinterpret_cast<CUdeviceptr>(args.out.data());
    auto width = static_cast<std::int32_t>(args.input.size(-1));
    const bool rank3 = args.input.ndim() == 3;
    auto heads = static_cast<std::int32_t>(rank3 ? args.input.size(1) : 1);
    std::int64_t x_row = args.input.stride(0), x_head = rank3 ? args.input.stride(1) : 0;
    std::int64_t y_row = args.out.stride(0), y_head = rank3 ? args.out.stride(1) : 0;
    float eps = attrs.eps;
    CUdeviceptr scratch = 0; // Present in Triton 3.4 even when unused.
    void *params[] = {&x, &weight, &out, &width, &heads, &x_row, &x_head,
                      &y_row, &y_head, &eps, &scratch};
    static_assert(sizeof(params) / sizeof(params[0]) == kParameters,
                  "RMS launcher does not match the emitted arguments");
    const auto rows = static_cast<unsigned>(args.input.size(0) * heads);
    binding_.launch(static_cast<CUstream>(context.stream), rows, kThreads, kShared, params);
  }

private:
  Binding binding_;
};

sdk::Provider<Contract> descriptor() {
  return {
      "external.nvidia.rms_norm.triton_aot", Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (context.device.type() != Device::Type::kNvidia ||
            args.input.dtype() != DataType::kFloat32 ||
            args.weight.dtype() != DataType::kFloat32 ||
            args.out.dtype() != DataType::kFloat32)
          return Support::No("external RMS package implements NVIDIA float32 only");
        if (args.input.numel() && !triton_cuda_aot::compatible(context.device, kCapability))
          return Support::No("AOT image requires a matching primary context");
        const auto heads = args.input.ndim() == 3 ? args.input.size(1) : 1;
        constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
        if (args.input.size(-1) > kBlock || heads > limit ||
            (heads && args.input.size(0) > limit / heads))
          return Support::No("Triton RMS shape exceeds the SM80 bundle");
        return Support::Yes();
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<TritonRms>(
            args.input.numel() ? triton_cuda_aot::prepare(context.device, kCubin, kEntry, kCapability)
                               : Binding{});
      },
      Device::Type::kNvidia};
}
} // namespace
struct external_triton_rms final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    registry.add(descriptor());
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, external_triton_rms)
