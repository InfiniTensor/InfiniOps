#pragma once

#include "transfer.h"
#include <infini/ops/contracts/copy.h>
#include <type_traits>

namespace infini::ops::movement {
// Tensor::copy_from drains its completion queue. A provider borrows views
// only for submission and must leave the caller's stream asynchronous.
template<class Native> class DirectPlan final : public sdk::Implementation<contracts::Copy> {
  transfer::rt::GraphContext owner_;
  transfer::Runs runs_;

  // Use at most one DMA submission. Multi-axis transposes, broadcast
  // and small or narrow gathers stay with the platform kernels.
  static bool gather(const Args &a, transfer::Runs runs) {
#if __has_include(<infini/rt/copy_layout.h>)
    if constexpr (!std::is_void_v<Native>) {
      if (runs.bytes < 2048 || runs.count * runs.bytes < (16u << 20) ||
          runs.count != a.out.size(runs.rank - 1) || !a.out.IsContiguous() ||
          a.input.shape() != a.out.shape())
        return false;
      const auto width = a.out.element_size();
      return infini::rt::copy_layout::pitchable(
          runs.count, runs.bytes / width, width, a.input.stride(runs.rank - 1),
          a.out.stride(runs.rank - 1));
    }
#endif
    return false;
  }

public:
  DirectPlan(transfer::rt::GraphContext owner, transfer::Runs runs)
      : owner_(owner), runs_(runs) {}
  static std::unique_ptr<DirectPlan> prepare(const Context &ctx, const Args &a) {
    const auto runs = transfer::Runs::describe(a.out, a.input, a.out);
    if (runs.count > 1 && !gather(a, runs)) return {};
    auto owner = transfer::context(ctx);
    if (!owner.valid()) return {};
    return std::make_unique<DirectPlan>(owner, runs);
  }
  Support binding_support(const Context &ctx) const override {
    return owner_.matches(transfer::context(ctx)) ? Support::Yes()
        : Support::No("InfiniRT Copy changed device or native context");
  }
  bool capture_safe() const override { return owner_.device.type() == Device::Type::kNvidia; }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!runs_.count || a.input.data() == a.out.data()) return;
    const auto stream = static_cast<transfer::rt::Stream>(ctx.stream);
    auto *dst = static_cast<char *>(const_cast<void *>(a.out.data()));
    const auto *src = static_cast<const char *>(a.input.data());
#if __has_include(<infini/rt/copy_layout.h>)
    if constexpr (!std::is_void_v<Native>) {
      if (runs_.count > 1) {
        const auto pitch = a.input.stride(runs_.rank - 1) * a.input.element_size();
        const auto status = infini::rt::copy_layout::submit_rows<Native>(
            stream, dst, runs_.bytes, src, pitch, runs_.bytes, runs_.count);
        if (status != Native::kSuccess)
          throw std::runtime_error("InfiniRT pitched copy failed: " + std::to_string(int(status)));
        return;
      }
    }
#endif
    transfer::submit(stream, dst, src, runs_.bytes);
  }
};
using DirectCopy = DirectPlan<void>;
#if __has_include(<infini/rt/copy_layout.h>)
using GatherOrDirectCopy = DirectPlan<transfer::rt::generated_detail::DefaultErrorRuntime>;
#else
using GatherOrDirectCopy = DirectCopy;
#endif
} // namespace infini::ops::movement
