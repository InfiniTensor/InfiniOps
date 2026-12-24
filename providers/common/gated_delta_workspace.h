#pragma once

#include <infini/ops/contracts/gated_delta_rule_backward.h>
#include "workspace.h"

namespace infini::ops::provider_detail {
// Workspace is supplied at execution, after tensor metadata is prepared.
// Check every live binding before even the first checkpoint submission.
inline void check_gated_delta_workspace(const Context &ctx,
                                        const contracts::GatedDeltaRuleBackward::Args &a,
                                        std::size_t bytes, std::size_t alignment) {
  if (!bytes) throw std::invalid_argument("gated delta requires a nonempty workspace");
  check_workspace(ctx, bytes, alignment,
                  {&a.q, &a.k, &a.v, &a.g, &a.beta, &a.grad_out,
                   &a.dq, &a.dk, &a.dv, &a.dg, &a.dbeta});
}
} // namespace infini::ops::provider_detail
