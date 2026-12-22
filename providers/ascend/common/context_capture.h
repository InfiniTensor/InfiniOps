#pragma once

#include <infini/ops/runtime.h>
#include <cstring>

// Qualification for graph capture with the pinned CANN bundle. Eager support
// is determined separately by each provider's contract and capability query.
namespace infini::ops::ascend::capture_910b2c {

inline bool matches(const char *soc) {
  return soc && std::strcmp(soc, "Ascend910B2C") == 0;
}

inline constexpr int qualified_width = 5120;

inline bool embedding(const Tensor &input, const Tensor &weight, const Tensor &out) {
  constexpr int probe_rows = 32;
  constexpr int vocabulary_rows = 151936;
  if (input.ndim() != 1 || weight.size(1) != qualified_width) return false;
  const bool fp32 = weight.dtype() == DataType::kFloat32 &&
                    input.dtype() == DataType::kInt32 && weight.size(0) == probe_rows;
  const bool bf16 = weight.dtype() == DataType::kBFloat16 && input.dtype() == DataType::kInt64 &&
                    (weight.size(0) == probe_rows || weight.size(0) == vocabulary_rows);
  const auto count = input.numel();
  if (count == 1 || count == 8) return fp32 || bf16;
  return bf16 && count >= 2 && count <= 4 && input.IsContiguous() &&
         weight.IsContiguous() && out.IsContiguous();
}

inline bool fused_add_rms_norm(const Tensor &input) {
  if (input.ndim() != 2 || input.size(1) != qualified_width) return false;
  const auto rows = input.size(0);
  return rows == 1 || rows == 8 || (rows == 4 && input.dtype() == DataType::kBFloat16);
}

} // namespace infini::ops::ascend::capture_910b2c
