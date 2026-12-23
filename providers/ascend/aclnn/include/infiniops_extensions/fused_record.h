#pragma once
#include <infini/ops/contracts/fused_add_rms_norm.h>

namespace infini::ops::sdk {
inline Policy fused_residual_record_policy() {
  return {std::string("ascend.aclnn.fused_add_rms_norm.record:") + contracts::FusedAddRmsNorm::hash};
}
} // namespace infini::ops::sdk
