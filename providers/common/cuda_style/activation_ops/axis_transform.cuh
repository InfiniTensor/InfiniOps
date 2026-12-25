#pragma once

#include <infini/ops/contracts/cumsum.h>
#include <infini/ops/contracts/flip_axis.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <cmath>

namespace infini::ops::cuda_style::axis_transform {

// Each lane owns an entire strided line. No temporary storage or cross-block
// dependency, including when the number of elements exceeds the grid size.
template <typename T, bool Reverse>
__global__ void transform_lines(const T* src, T* dst, std::size_t lines,
                                std::size_t length, std::size_t inner) {
  for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < lines;
       i += std::size_t(gridDim.x) * blockDim.x) {
    const auto offset = (i / inner) * inner * length + (i % inner);
    T acc{};
    for (std::size_t k = 0; k < length; ++k) {
      const auto j = offset + k * inner;
      if constexpr (Reverse) {
        dst[j] = src[offset + (length - k - 1) * inner];
      } else {
        acc += src[j];
        dst[j] = acc;
      }
    }
  }
}

template <class Backend, class Op> class AxisPlan final : public sdk::Implementation<Op> {
  using Args = typename Op::Args;
  using Attrs = typename Op::Attrs;
  template <class T>
  void launch(const Context& ctx, const Args& a, const Attrs& attr) {
    if (!a.out.numel()) return;
    const auto length = a.input.size(attr.axis);
    const auto lines = a.input.numel() / length;
    const auto inner = a.input.stride(attr.axis);
    // A singleton dimension may have arbitrary stride, even for dense tensors.
    const auto blocks = std::min<std::size_t>((lines - 1) / 128 + 1, 65535);
    transform_lines<T, std::is_same_v<Op, contracts::FlipAxis>>
        <<<blocks, 128, 0, static_cast<typename Backend::Stream>(ctx.stream)>>>(
            static_cast<const T*>(a.input.data()), static_cast<T*>(const_cast<void*>(a.out.data())),
            lines, length, length == 1 ? 1 : inner);
    Backend::check_launch();
  }
public:
  bool capture_safe() const override { return false; }
  void execute(const Context& ctx, const Args& a, const Attrs& attr) override {
    switch (a.input.dtype()) {
    case DataType::kInt32: return launch<std::uint32_t>(ctx, a, attr);
    case DataType::kInt64: return launch<std::uint64_t>(ctx, a, attr);
    case DataType::kFloat32: return launch<float>(ctx, a, attr);
    default: throw std::invalid_argument("unexpected axis dtype");
    }
  }
};

template <class Backend, class Op>
void install(sdk::Registry& registry, const std::string &name) {
  constexpr auto device = Backend::device;
  registry.add<Op>({name, Op::hash,
    [](const Context& ctx, const typename Op::Args& a, const typename Op::Attrs&) {
      if (!a.input.IsContiguous() || !a.out.IsContiguous())
        return Support::No("axis provider requires contiguous tensors");
      return (ctx.stream && Backend::current(ctx)) ? Support::Yes() : Support::No("wrong device or stream");
    },
    [](const Context&, const typename Op::Args&, const typename Op::Attrs&) {
      return std::make_unique<AxisPlan<Backend, Op>>();
    }, device});
  registry.set_default<Op>(device, name);
}
template<class Backend>
void install_all(sdk::Registry &r, const std::string &prefix) {
  install<Backend, contracts::Cumsum>(r, prefix + ".cumsum");
  install<Backend, contracts::FlipAxis>(r, prefix + ".flip_axis");
}
} // namespace infini::ops::cuda_style::axis_transform
