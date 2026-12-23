#pragma once
#include <infini/ops/contracts/fused_add_rms_norm.h>

namespace infini::ops::cpu {
using ResidualNorm = contracts::FusedAddRmsNorm;
INFINIOPS_INTERNAL void submit_residual_norm(const ResidualNorm::Args &, float);
} // namespace infini::ops::cpu
