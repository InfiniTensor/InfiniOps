#pragma once

#include <infini/ops/runtime.h>
#include <infini/rt/extensions.h>
#if __has_include(<infini/rt/copy_layout.h>)
#include <infini/rt/copy_layout.h>
#endif

#include <cstddef>
#include <stdexcept>
#include <string>

namespace infini::ops::movement::transfer {
namespace rt = infini::rt::runtime;

inline rt::GraphContext context(const Context &ctx) {
  if (!ctx.stream || ctx.device.type() == Device::Type::kCpu ||
      ctx.device.type() != infini::rt::runtime_device_type()) return {};
  auto owner = rt::CurrentGraphContext(static_cast<rt::Stream>(ctx.stream));
  if (!owner.valid() || owner.device != ctx.device) return {};
  return owner;
}

// The RT can check stream ownership on backends with a native stream query.
// With Scope::Current it certifies only the current context. The owner of the
// borrowed stream must establish its provenance and order foreign producers.
inline Support supports(const Context &ctx) {
  return context(ctx).valid() ? Support::Yes()
                              : Support::No("requires an active InfiniRT device and compatible stream");
}

inline void submit(rt::Stream stream, char *dst, const char *src, std::size_t bytes) {
  const auto status = rt::MemcpyAsync(dst, src, bytes, rt::kMemcpyDeviceToDevice, stream);
  if (status != rt::kSuccess)
    throw std::runtime_error("InfiniRT device copy failed: " + std::to_string(int(status)));
}

// Copy and Cat validate nonnegative strides, spans, shape and aliasing before
// dispatch. The logical extents are the output for Copy and one input for Cat.
// No borrowed address or storage handle is retained by a prepared plan.
struct Runs {
  std::size_t rank, count, bytes;

  static Runs describe(const Tensor &shape, const Tensor &src, const Tensor &dst) {
    const auto n = shape.numel();
    if (!n) return {};
#if __has_include(<infini/rt/copy_layout.h>)
    const auto [rank, width] = infini::rt::copy_layout::suffix(shape, src, dst);
#else
    // Older pinned SDKs have no shared copy layout helper.
    auto rank = shape.ndim();
    const auto pad = rank - src.ndim();
    std::size_t width = 1;
    while (rank) {
      const auto d = rank - 1;
      if (shape.size(d) != 1 &&
          (d < pad || src.size(d - pad) == 1 ||
           std::size_t(src.stride(d - pad)) != width || std::size_t(dst.stride(d)) != width))
        break;
      width *= shape.size(d);
      --rank;
    }
#endif
    return {rank, n / width, width * shape.element_size()};
  }

  template<class Submit>
  void each(const Tensor &shape, const Tensor &src, const Tensor &dst,
            std::size_t destination_offset, Submit emit) const {
    if (!count) return;
    auto *out = static_cast<char *>(const_cast<void *>(dst.data()));
    const auto *in = static_cast<const char *>(src.data());
    const auto pad = shape.ndim() - src.ndim();
    for (std::size_t i = 0; i < count; ++i) {
      std::size_t from = 0, to = destination_offset, q = i;
      for (auto d = rank; d-- > 0;) {
        const auto x = q % shape.size(d);
        q /= shape.size(d);
        if (d >= pad && src.size(d - pad) != 1) from += x * src.stride(d - pad);
        to += x * dst.stride(d);
      }
      emit(out + to * dst.element_size(), in + from * src.element_size(), bytes);
    }
  }
};
} // namespace infini::ops::movement::transfer
