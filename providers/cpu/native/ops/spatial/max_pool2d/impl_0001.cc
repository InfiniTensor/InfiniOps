#include <infini/ops/contracts/max_pool2d.h>

#include <cmath>

namespace {
using namespace infini::ops;
using Contract = contracts::MaxPool2d;

struct Window {
  std::int64_t first, end;
};

Window window(std::int64_t index, std::int64_t input, std::int64_t kernel,
              std::int64_t stride, std::int64_t padding, std::int64_t dilation) {
  const auto start = index * stride - padding;
  const auto end = std::min(start + (kernel - 1) * dilation + 1, input);
  const auto clipped_start = start < 0 ? start + ((-start + dilation - 1) / dilation) * dilation
                                       : start;
  return {clipped_start, end};
}

class CpuMaxPool2d final : public sdk::Kernel<Contract> {
public:
  void execute(const Context &, const Contract::Args &args, const Contract::Attrs &attrs) override {
    const auto &input = args.input;
    const auto &out = args.out;
    const auto *source = static_cast<const float *>(input.data());
    auto *destination = static_cast<float *>(const_cast<void *>(out.data()));
    auto *indices = args.indices
        ? static_cast<std::int64_t *>(const_cast<void *>(args.indices->data())) : nullptr;
    const auto &stride = attrs.stride.empty() ? attrs.kernel : attrs.stride;
    const auto width = out.size(-1), height = out.size(-2), channels = out.size(-3);
    const auto input_width = static_cast<std::int64_t>(input.size(-1));
    const auto input_batch_stride = input.ndim() == 4 ? input.stride(0) : 0;
    const auto elements = out.numel();
    for (std::size_t i = 0; i < elements; ++i) {
      const auto plane = i / width / height;
      const auto base = plane / channels * input_batch_stride + plane % channels * input.stride(-3);
      const auto rows = window(i / width % height, input.size(-2), attrs.kernel[0],
                               stride[0], attrs.padding[0], attrs.dilation[0]);
      const auto cols = window(i % width, input_width, attrs.kernel[1],
                               stride[1], attrs.padding[1], attrs.dilation[1]);
      float maximum = -std::numeric_limits<float>::infinity();
      std::int64_t winner = -1;
      for (auto y = rows.first; y < rows.end; y += attrs.dilation[0]) {
        for (auto x = cols.first; x < cols.end; x += attrs.dilation[1]) {
          const auto value = source[base + y * input.stride(-2) + x * input.stride(-1)];
          if (winner < 0 || value > maximum || std::isnan(value)) {
            maximum = value;
            winner = y * input_width + x;
          }
        }
      }
      destination[detail::strided_offset(out, i)] = maximum;
      if (indices)
        indices[detail::strided_offset(*args.indices, i)] = winner;
    }
  }
};

sdk::Provider<Contract> bind(const sdk::detail::FixedProviderDescriptor &record) {
  return {
      std::string(record.id), Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return args.out.dtype() == DataType::kFloat32 ? Support::Yes()
            : Support::No("CPU MaxPool2d requires FP32 storage");
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<CpuMaxPool2d>();
      }, record.device};
}
constexpr sdk::detail::FixedProviderCatalog catalog{std::array{
    sdk::detail::FixedProviderDescriptor::describe<Contract, bind>(
        "builtin.cpu.max_pool2d.f32", Device::Type::kCpu)}};

auto cpu_max_pool2d() { return sdk::detail::LinkedProvider::from<catalog>(); }
} // namespace

INFINIOPS_REGISTER_PROVIDER(cpu_native_max_pool2d, cpu_max_pool2d)
