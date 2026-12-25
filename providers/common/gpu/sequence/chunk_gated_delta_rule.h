#pragma once
#include "delta.h"
#include <infini/ops/contracts/chunk_gated_delta_rule.h>

namespace {
struct Native final : DeltaBase<contracts::ChunkGatedDeltaRule> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    run(ctx, a, v, IndexView(a.cu_seqlens));
  }
};
} // namespace
