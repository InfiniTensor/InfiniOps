#include <infini/ops/contracts/avg_pool2d.h>

namespace {
using namespace infini::ops;
using Contract = contracts::AvgPool2d;

struct Window {
  std::int64_t begin, end, padded_width;
};

Window window(std::int64_t index, std::int64_t input, std::int64_t kernel,
              std::int64_t stride, std::int64_t pad) {
  const auto begin = index * stride - pad;
  const auto end = std::min(begin + kernel, input + pad);
  return {std::max<std::int64_t>(begin, 0), std::min(end, input), end - begin};
}

class CpuAvgPool2d final : public sdk::Kernel<Contract> {
public:
  void execute(const Context &, const Contract::Args &args, const Contract::Attrs &attrs) override {
    const auto &input = args.input;
    auto out = args.out;
    const auto *source = static_cast<const float *>(input.data());
    auto *destination = static_cast<float *>(out.data());
    const auto &stride = attrs.stride.empty() ? attrs.kernel : attrs.stride;
    const auto width = out.size(-1), height = out.size(-2), channels = out.size(-3);
    const auto input_batch_stride = input.ndim() == 4 ? input.stride(0) : 0;
    for (std::size_t i = 0; i < out.numel(); ++i) {
      const auto plane = i / width / height;
      const auto base = plane / channels * input_batch_stride + plane % channels * input.stride(-3);
      const auto rows = window(i / width % height, input.size(-2), attrs.kernel[0],
                               stride[0], attrs.padding[0]);
      const auto cols = window(i % width, input.size(-1), attrs.kernel[1],
                               stride[1], attrs.padding[1]);
      float sum = 0;
      for (auto y = rows.begin; y < rows.end; ++y)
        for (auto x = cols.begin; x < cols.end; ++x)
          sum += source[base + y * input.stride(-2) + x * input.stride(-1)];
      const auto divisor = attrs.divisor_override.value_or(attrs.count_include_pad
          ? rows.padded_width * cols.padded_width
          : (rows.end - rows.begin) * (cols.end - cols.begin));
      destination[detail::strided_offset(out, i)] = sum / static_cast<float>(divisor);
    }
  }
};

sdk::Provider<Contract> bind(const sdk::detail::FixedProviderDescriptor &record) {
  return {
      std::string(record.id), Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return args.out.dtype() == DataType::kFloat32 ? Support::Yes()
            : Support::No("CPU AvgPool2d requires FP32 storage");
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<CpuAvgPool2d>();
      }, record.device};
}
constexpr sdk::detail::FixedProviderCatalog catalog{std::array{
    sdk::detail::FixedProviderDescriptor::describe<Contract, bind>(
        "builtin.cpu.avg_pool2d.f32", Device::Type::kCpu)}};

auto cpu_avg_pool2d() { return sdk::detail::LinkedProvider::from<catalog>(); }
} // namespace

INFINIOPS_REGISTER_PROVIDER(cpu_native_avg_pool2d, cpu_avg_pool2d)
