#pragma once
#include <infini/ops/runtime.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <cstdint>
__device__ inline bool normalize_index_pair(std::int64_t &row,std::int64_t &col,std::int64_t height,std::int64_t width){
 if(row < -height || row >= height || col < -width || col >= width)return false;
 if(row < 0)row += height;
 if(col < 0)col += width;
 return true;
}

namespace infini::ops::metax_pairs {
// The status word lives through the D2H transfer, even for a rejected index.
// Preserve the native allocator only when there is no managed binding.
template <class Submit>
bool valid(const Context &ctx, PlanScratch &scratch, Submit submit) {
  auto check = [](mcError_t error) {
    if (error != mcSuccess) throw std::runtime_error(mcGetErrorString(error));
  };
  const auto stream = static_cast<mcStream_t>(ctx.stream);
  const bool pooled = scratch.bind(ctx, sizeof(int), alignof(int));
  auto *status = pooled ? static_cast<int *>(scratch.data()) : nullptr;
  if (!pooled) check(mcMalloc(reinterpret_cast<void **>(&status), sizeof(int)));
  int host = 0;
  try {
    check(mcMemsetAsync(status, 0, sizeof(int), stream));
    submit(status);
    check(mcPeekAtLastError());
    check(mcMemcpyAsync(&host, status, sizeof(int), mcMemcpyDeviceToHost, stream));
    check(mcStreamSynchronize(stream));
  } catch (...) {
    if (mcStreamSynchronize(stream) == mcSuccess && !pooled) mcFree(status);
    throw;
  }
  if (!pooled) check(mcFree(status));
  return host == 0;
}
} // namespace infini::ops::metax_pairs
