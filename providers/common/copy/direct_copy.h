#pragma once

#include "transfer.h"
#include <infini/ops/contracts/copy.h>

namespace infini::ops::movement {
// Tensor::copy_from drains its completion queue. A provider borrows views
// only for submission and must leave the caller's stream asynchronous.
class DirectCopy final : public sdk::Implementation<contracts::Copy> {
  transfer::rt::GraphContext owner_;
  transfer::Runs runs_;

public:
  DirectCopy(transfer::rt::GraphContext owner, transfer::Runs runs)
      : owner_(owner), runs_(runs) {}
  static std::unique_ptr<DirectCopy> prepare(const Context &ctx, const Args &a) {
    const auto runs = transfer::Runs::describe(a.out, a.input, a.out);
    // Prefer the platform's pitched, transpose and broadcast kernels over
    // multiple DMA submissions. A contiguous singleton expansion is free.
    if (runs.count > 1) return {};
    auto owner = transfer::context(ctx);
    if (!owner.valid()) return {};
    return std::make_unique<DirectCopy>(owner, runs);
  }
  Support binding_support(const Context &ctx) const override {
    return owner_.matches(transfer::context(ctx)) ? Support::Yes()
        : Support::No("InfiniRT Copy changed device or native context");
  }
  bool capture_safe() const override { return owner_.device.type() == Device::Type::kNvidia; }
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!runs_.count || a.input.data() == a.out.data()) return;
    transfer::submit(static_cast<transfer::rt::Stream>(ctx.stream),
        static_cast<char *>(const_cast<void *>(a.out.data())),
        static_cast<const char *>(a.input.data()), runs_.bytes);
  }
};
} // namespace infini::ops::movement
