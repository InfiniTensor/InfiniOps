#pragma once

#include <mudnncxx/mudnn.h>

#include <cstdio>
#include <cstdlib>

namespace infini::ops::moore {

[[noreturn]] inline void Fail(const char* operation, int status) {
  std::fprintf(stderr, "InfiniOps Moore: %s failed (status %d)\n", operation,
               status);
  std::abort();
}

// Only unsupported plans may fall back. Never retry an execution failure.
inline bool Supported(musa::dnn::Status status,
                      bool invalid_is_unsupported = false) {
  using Status = musa::dnn::Status;
  if (status == Status::SUCCESS) return true;
  if (status == Status::NOT_SUPPORTED || status == Status::ARCH_MISMATCH ||
      (invalid_is_unsupported && status == Status::INVALID_PARAMETER))
    return false;
  Fail("muDNN", static_cast<int>(status));
}

}  // namespace infini::ops::moore
