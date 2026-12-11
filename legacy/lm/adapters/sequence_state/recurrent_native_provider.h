#pragma once

#include <infini/ops/compat/canonical_provider.h>
#include <infini/ops/contracts/recurrent_gated_delta_rule.h>
#include "native/cuda/nvidia/ops/recurrent_gated_delta_rule/kernel.h"
#include "strict_recurrent.h"

namespace infini::ops::lm_contract {
using LegacyRecurrent = Operator<RecurrentGatedDeltaRule, Device::Type::kNvidia>;
}

namespace infini::ops::compat {
template <>
struct CanonicalNativeType<lm_contract::LegacyRecurrent,
                           contracts::RecurrentGatedDeltaRule> {
  using type = lm_contract::StrictRecurrent;
};
}
