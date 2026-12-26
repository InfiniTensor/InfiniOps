#pragma once

#include <infini/ops/contracts/addmm.h>

#include <cstdint>

namespace infini::ops::hygon {

// Called after Addmm v1 validation (ranks, compatible shapes, dtype,
// device and output disjointness). Plan rebindings can change addresses.
inline bool matches_addmm_qkv(const contracts::Addmm::Args &a,
                              const contracts::Addmm::Attrs &v) {
  if (a.out.dtype() != DataType::kBFloat16 || v.full_fp32 ||
      v.alpha != 1.f || v.beta != 1.f)
    return false;
  const auto rows = a.out.size(0);
  if (rows != 256 && rows != 396 && rows != 748) return false;
  if (a.input.size(1) != 1152 || a.out.size(1) != 3456 ||
      a.input.stride(0) != 1152 || a.input.stride(1) != 1 ||
      a.other.stride(0) != 1 || a.other.stride(1) != 1152 ||
      a.out.stride(0) != 3456 || a.out.stride(1) != 1 ||
      a.bias.ndim() != 1 || a.bias.size(0) != 3456 || a.bias.stride(0) != 1)
    return false;
  const auto address = [](const Tensor &t) { return reinterpret_cast<std::uintptr_t>(t.data()); };
  // Preserve the alignment of the DTK tail output as well as the pack loads.
  return (address(a.input) | address(a.other) | address(a.out)) % 16 == 0 &&
         address(a.bias) % 2 == 0;
}

} // namespace infini::ops::hygon
