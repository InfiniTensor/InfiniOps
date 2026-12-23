#pragma once

#include <infini/ops/provider_sdk.h>
#include <cuda.h>
#include <stdexcept>
#include <string>

namespace infini::ops::nvidia {
// A mismatched binding can disqualify a provider. A failed driver query
// must propagate, even when selecting candidates before submission.
inline Support checked_context(const Context &ctx, CUcontext &owner,
                               unsigned long long *id = nullptr) {
  if (ctx.device.type() != Device::Type::kNvidia)
    return Support::No("expected a CUDA device");
  auto checked = [](CUresult result, const char *api) {
    if (result != CUDA_SUCCESS)
      throw std::runtime_error(std::string(api) + " failed: " + std::to_string(result));
  };
  checked(cuCtxGetCurrent(&owner), "cuCtxGetCurrent");
  if (!owner) return Support::No("no current CUDA context");
  const auto stream = static_cast<CUstream>(ctx.stream);
  if (stream && stream != CU_STREAM_LEGACY && stream != CU_STREAM_PER_THREAD) {
    CUcontext actual = nullptr;
    checked(cuStreamGetCtx(stream, &actual), "cuStreamGetCtx");
    if (actual != owner) return Support::No("stream belongs to a different CUDA context");
  }
  CUdevice ordinal = -1;
  checked(cuCtxGetDevice(&ordinal), "cuCtxGetDevice");
  if (ordinal < 0 || static_cast<size_t>(ordinal) != ctx.device.index())
    return Support::No("device differs from the current CUDA context");
  if (id) checked(cuCtxGetId(owner, id), "cuCtxGetId");
  return Support::Yes();
}
} // namespace infini::ops::nvidia
