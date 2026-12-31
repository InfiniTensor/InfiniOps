#pragma once
#include <infini/ops/export.h>
#include <cstddef>

namespace infini::ops {
// A borrowed description of one synchronous dispatcher call in a reviewed
// generated ATen implementation. No ownership or dependency on Torch headers.
// device_type/index use c10 numbering. TensorImpl identities follow schema
// order (including out, omitting scalar arguments).
struct AtenCall {
  const char *contract;
  const char *schema;
  const char *overload;
  int device_type;
  int device_index;
  const void *const *tensor_impls;
  std::size_t tensor_count;
};

// Null outside instrumented calls, including SDKs built without ATen.
// Never retain the pointer beyond this call or pass it to another thread.
INFINIOPS_API const AtenCall *current_aten_call() noexcept;

// Claim the current call once, after verifying the surrounding plan, dispatcher
// overload and actual operands. Nested dispatcher operations do not acquire
// authorization from a parent claim. Inspection remains valid until return.
INFINIOPS_API bool claim_aten_call(const AtenCall *call) noexcept;
} // namespace infini::ops
