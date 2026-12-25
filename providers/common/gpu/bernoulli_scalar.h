#pragma once
#include "samples.h"
#include <infini/ops/contracts/bernoulli_scalar.h>
namespace {
struct Native final : Logical<contracts::BernoulliScalar> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    samples<true><<<blocks(a.out.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        Floating(a.out), 0, v.probability, a.seed, a.offset);
    check_launch();
  }
};
} // namespace
