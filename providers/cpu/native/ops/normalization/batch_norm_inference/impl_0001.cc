#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/batch_norm_inference.h>

#include <cmath>

namespace {
using namespace infini::ops;
using Op = contracts::BatchNormInference;

float channel_value(const Tensor &tensor, std::size_t channel) {
  return static_cast<const float *>(tensor.data())[channel * tensor.stride(0)];
}

struct Impl final : sdk::Implementation<Op> {
  static constexpr sdk::source::Fixed registration{"builtin.cpu.batch_norm_inference.f32", Device::Type::kCpu};

  static Support supports(const Context &, const Args &args, const Attrs &) {
    return args.out.dtype() == DataType::kFloat32 ? Support::Yes()
        : Support::No("CPU BatchNormInference requires FP32 storage");
  }
  void execute(const Context &, const Args &args, const Attrs &attrs) override {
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
} // namespace

INFINIOPS_REGISTER_IMPL_PRIMARY(Impl)
