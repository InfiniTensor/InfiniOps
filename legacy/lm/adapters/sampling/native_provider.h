#pragma once

#include <infini/ops/compat/canonical_provider.h>
#include <infini/ops/contracts/top_k_top_p_sampling_from_logits.h>
#include "linked/tvm_ffi/nvidia/ops/top_k_top_p_sampling_from_logits/flashinfer.h"
#include "strict_sampling.h"

namespace infini::ops::lm_contract {
using LegacySampling = Operator<TopKTopPSamplingFromLogits, Device::Type::kNvidia, 16>;
}

namespace infini::ops::compat {
template <>
struct CanonicalNativeType<lm_contract::LegacySampling,
                           contracts::TopKTopPSamplingFromLogits> {
  using type = lm_contract::StrictSampling;
};
}
