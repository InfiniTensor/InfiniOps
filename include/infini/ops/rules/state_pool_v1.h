#pragma once
#include <infini/ops/rules/stateful_views_v1.h>
#include <initializer_list>
#include <optional>

namespace infini::ops::rules::state_pool_detail {
inline bool floating(DataType dtype) {
  return dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 || dtype == DataType::kFloat32;
}
inline bool index_type(DataType dtype) {
  return dtype == DataType::kInt32 || dtype == DataType::kInt64;
}
inline Support requests(std::size_t batch, const std::optional<Tensor> &cu, std::size_t &count) {
  count = batch;
  if (cu) {
    if (batch != 1 || cu->ndim() != 1 || cu->size(0) < 2 || !index_type(cu->dtype()))
      return Support::No("packed state requests require physical batch one and an I32/I64 boundary vector");
    count = cu->size(0) - 1;
  }
  return Support::Yes();
}
inline bool index_vector(const std::optional<Tensor> &index, std::size_t count) {
  return !index || (index->shape() == Tensor::Shape{count} && index_type(index->dtype()));
}
inline const Tensor *pointer(const std::optional<Tensor> &tensor) { return tensor ? &*tensor : nullptr; }

// Pool updates are read/write within one operation. Separate final state may
// alias the exact initial view, subject to per-request read/write data hazards.
inline Support storage(std::initializer_list<const Tensor *> reads, const Tensor &pool,
    const Tensor &out, const std::optional<Tensor> &final, bool indexed,
    bool require_storage, const Tensor *inplace_output_input = nullptr) {
  for (const auto *read : reads) {
    if (!read) continue;
    const auto support = stateful_detail::view(*read, false, require_storage);
    if (!support) return support;
  }
  const Tensor *writes[] = {&out, indexed ? &pool : pointer(final)};
  for (const auto *write : writes) {
    if (!write) return Support::No("state operation has no final destination");
    auto support = stateful_detail::view(*write, true, require_storage);
    if (!support) return support;
    for (const auto *read : reads) {
      if (!read || (write == &pool && read == &pool)) continue;
      const bool exact = (write == pointer(final) && read == &pool) ||
                         (write == &out && read == inplace_output_input);
      support = stateful_detail::relationship(*read, *write, require_storage, exact);
      if (!support) return support;
    }
  }
  return stateful_detail::relationship(*writes[0], *writes[1], require_storage);
}
} // namespace infini::ops::rules::state_pool_detail
