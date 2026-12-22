#pragma once

#include <stdexcept>

namespace infini::ops::provider_detail {
// A failed vendor call may modify its output without transferring ownership.
// Only publish a non-null handle after the provider's status check succeeds.
template <class Handle, class Create, class Check, class... Details>
void checked_create(Handle &owner, Create create, Check check, Details... details) {
  Handle raw{};
  check(create(&raw), details...);
  if (!raw)
    throw std::runtime_error("provider creation succeeded with a null handle");
  owner = raw;
}
} // namespace infini::ops::provider_detail
