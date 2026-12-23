#include <infini/ops/contracts/onnx_gather.h>
#include <cstring>

namespace {
using namespace infini::ops;
using Contract = contracts::OnnxGather;

class Gather final : public sdk::Kernel<Contract> {
public:
  void execute(const Context &, const Contract::Args &a,
               const Contract::Attrs &attr) override {
    if (!a.out.numel()) return;
    const auto axis = attr.axis < 0 ? attr.axis + static_cast<int64_t>(a.input.ndim()) : attr.axis;
    const auto extent = static_cast<int64_t>(a.input.size(axis));
    std::size_t inner = 1;
    for (std::size_t d = axis + 1; d < a.input.ndim(); ++d) inner *= a.input.size(d);
    auto index = [&](std::size_t n) -> int64_t {
      auto off = detail::strided_offset(a.indices, n);
      if (a.indices.dtype() == DataType::kInt32)
        return static_cast<const int32_t *>(a.indices.data())[off];
      return static_cast<const int64_t *>(a.indices.data())[off];
    };
    // Check the full index set before touching the destination.
    const auto count = a.indices.numel();
    for (std::size_t n = 0; n < count; ++n) {
      const auto id = index(n);
      if (id < -extent || id >= extent) throw std::out_of_range("Gather index outside axis");
    }
    const auto *src = static_cast<const unsigned char *>(a.input.data());
    auto *dst = static_cast<unsigned char *>(const_cast<void *>(a.out.data()));
    const auto bytes = a.out.element_size();
    for (std::size_t n = 0; n < a.out.numel(); ++n) {
      const auto id = index(n / inner % count);
      const auto row = n / inner / count * extent + (id < 0 ? id + extent : id);
      std::memcpy(dst + bytes * detail::strided_offset(a.out, n),
                  src + bytes * detail::strided_offset(a.input, row * inner + n % inner), bytes);
    }
  }
};

sdk::Provider<Contract> bind(const sdk::detail::FixedProviderDescriptor &record) {
  return {std::string(record.id), Contract::hash,
          [](const Context &, const Contract::Args &, const Contract::Attrs &) {
            return Support::Yes();
          },
          [](const Context &, const Contract::Args &, const Contract::Attrs &) {
            return std::make_unique<Gather>();
          }, record.device};
}
constexpr sdk::detail::FixedProviderCatalog catalog{std::array{
    sdk::detail::FixedProviderDescriptor::describe<Contract, bind>(
        "builtin.cpu.onnx_gather", Device::Type::kCpu)}};
auto cpu_onnx_gather() { return sdk::detail::LinkedProvider::from<catalog>(); }
} // namespace

INFINIOPS_REGISTER_PROVIDER(cpu_native_onnx_gather, cpu_onnx_gather)
