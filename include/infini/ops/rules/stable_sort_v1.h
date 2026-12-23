#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

namespace infini::ops::rules {
template <unsigned Version, class Args, class Attrs>
Support stable_sort(const Context &ctx, const Args &a, const Attrs &, bool storage, bool) {
  static_assert(Version == 1, "unsupported StableSort version");
  for (const auto *t : {&a.input, &a.values, &a.indices}) {
    if (t->device() != ctx.device || t->dtype() != DataType::kInt64 ||
        t->ndim() != 1 || t->shape() != a.input.shape() ||
        (t->numel() && !t->IsContiguous()))
      return Support::No("StableSort requires matching contiguous int64 vectors on one device");
  }
  using namespace unary_detail;
  auto valid = validate_storage(a.input, a.values, storage, Aliasing::Disjoint);
  if (!valid) return valid;
  valid = validate_storage(a.input, a.indices, storage, Aliasing::Disjoint);
  if (!valid) return valid;
  return validate_storage(a.values, a.indices, storage, Aliasing::Disjoint);
}
}  // namespace infini::ops::rules
