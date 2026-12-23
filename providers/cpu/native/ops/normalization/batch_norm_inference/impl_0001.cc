#include <infini/ops/contracts/batch_norm_inference.h>

#include <cmath>

namespace {
using namespace infini::ops;
using Contract = contracts::BatchNormInference;

float channel_value(const Tensor &tensor, std::size_t channel) {
  return static_cast<const float *>(tensor.data())[channel * tensor.stride(0)];
}

class CpuBatchNormInference final : public sdk::Kernel<Contract> {
public:
  void execute(const Context &, const Contract::Args &args, const Contract::Attrs &attrs) override {
    const auto elements = args.out.numel();
    if (!elements)
      return;
    const auto *input = static_cast<const float *>(args.input.data());
    auto *out = static_cast<float *>(const_cast<void *>(args.out.data()));
    const auto batches = args.input.size(0), channels = args.input.size(1);
    const auto spatial = elements / batches / channels;
    for (std::size_t n = 0; n < batches; ++n) {
      for (std::size_t c = 0; c < channels; ++c) {
        const auto mean = channel_value(args.mean, c);
        const auto variance = channel_value(args.variance, c);
        const auto adjusted_variance = variance + attrs.epsilon;
        const auto std_dev = adjusted_variance == 0 ? 0.0 : std::sqrt(adjusted_variance);
        const auto scale = args.scale ? channel_value(*args.scale, c) : 1.0F;
        const auto bias = args.bias ? channel_value(*args.bias, c) : 0.0F;
        const auto start = (n * channels + c) * spatial;
        for (std::size_t i = start; i < start + spatial; ++i) {
          const double value = input[detail::strided_offset(args.input, i)];
          auto normalized = (value - mean) / std_dev;
          if (args.scale)
            normalized *= scale;
          if (args.bias)
            normalized += bias;
          out[detail::strided_offset(args.out, i)] = static_cast<float>(normalized);
        }
      }
    }
  }
};

sdk::Provider<Contract> bind(const sdk::detail::FixedProviderDescriptor &record) {
  return {
      std::string(record.id), Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return args.out.dtype() == DataType::kFloat32 ? Support::Yes()
            : Support::No("CPU BatchNormInference requires FP32 storage");
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<CpuBatchNormInference>();
      }, record.device};
}
constexpr sdk::detail::FixedProviderCatalog catalog{std::array{
    sdk::detail::FixedProviderDescriptor::describe<Contract, bind>(
        "builtin.cpu.batch_norm_inference.f32", Device::Type::kCpu)}};

auto cpu_batch_norm_inference() { return sdk::detail::LinkedProvider::from<catalog>(); }
} // namespace

INFINIOPS_REGISTER_PROVIDER(cpu_native_batch_norm_inference, cpu_batch_norm_inference)
