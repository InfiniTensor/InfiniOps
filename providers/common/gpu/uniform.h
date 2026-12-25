#pragma once
#include "samples.h"
#include <infini/ops/contracts/uniform.h>
namespace {
struct Native final : Logical<contracts::Uniform> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    samples<false><<<blocks(a.out.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.out), v.from, v.to, a.seed, a.offset);
    check_launch();
  }
};
} // namespace
