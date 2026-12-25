#pragma once
#include "delta.h"
#include <infini/ops/contracts/recurrent_gated_delta_rule.h>

namespace {
struct Native final : DeltaBase<contracts::RecurrentGatedDeltaRule> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    run(ctx, a, v, {});
  }
};
} // namespace
