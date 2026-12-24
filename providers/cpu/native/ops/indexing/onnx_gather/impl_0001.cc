#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/onnx_gather.h>
#include <cstring>

namespace {
using namespace infini::ops;
using Op = contracts::OnnxGather;

struct Impl final : sdk::Implementation<Op> {
  static constexpr sdk::source::Fixed registration{"builtin.cpu.onnx_gather", Device::Type::kCpu};

  void execute(const Context &, const Args &a,
               const Attrs &attr) override {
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
} // namespace

INFINIOPS_REGISTER_IMPL_PRIMARY(Impl)
