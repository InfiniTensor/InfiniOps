#pragma once

#include <mcblas/mcblas.h>

#include <stdexcept>
#include <string>

namespace infini::ops::metax {
inline mcblasHandle_t legacy_gemm_handle() {
  thread_local mcblasHandle_t handle = [] {
    mcblasHandle_t created{};
    const auto status = mcblasCreate(&created);
    if (status != MCBLAS_STATUS_SUCCESS || !created) {
      if (created)
        mcblasDestroy(created);
      throw std::runtime_error("creating GEMM BLAS handle failed: " +
                               std::to_string(static_cast<int>(status)));
    }
    return created;
  }();
  return handle;
}
} // namespace infini::ops::metax
