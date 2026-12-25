#include "launch.h"
#include <infini/ops/contracts/rms_norm.h>
#include <limits>
namespace {
using namespace infini::ops;
using Contract = contracts::RmsNorm;
class ExternalRms final : public sdk::Kernel<Contract> {
public:
  bool capture_safe() const override { return true; }
  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    auto out = args.out;
    const bool rank3 = args.input.ndim() == 3;
    external_rms::launch(static_cast<const float *>(args.input.data()),
                         static_cast<const float *>(args.weight.data()),
                         static_cast<float *>(out.data()), args.input.size(0),
                         rank3 ? args.input.size(1) : 1, args.input.size(-1),
                         args.input.stride(0), rank3 ? args.input.stride(1) : 0,
                         out.stride(0), rank3 ? out.stride(1) : 0, attrs.eps,
                         static_cast<cudaStream_t>(context.stream));
  }
};
sdk::Provider<Contract> descriptor() {
  return {
      "external.nvidia.rms_norm.f32", Contract::hash,
      [](const Context &context, const Contract::Args &args,
         const Contract::Attrs &) {
        if (context.device.type() != Device::Type::kNvidia ||
            args.input.dtype() != DataType::kFloat32 ||
            args.weight.dtype() != DataType::kFloat32 ||
            args.out.dtype() != DataType::kFloat32)
          return Support::No(
              "external RMS package implements NVIDIA float32 only");
        const auto rows = args.input.size(0) *
                          (args.input.ndim() == 3 ? args.input.size(1) : 1);
        if (rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
          return Support::No("external RMS row count exceeds launcher limits");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<ExternalRms>();
      },
      Device::Type::kNvidia};
}
} // namespace
struct external_nvidia_rms_norm_f32 final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    registry.add(descriptor());
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, external_nvidia_rms_norm_f32)
