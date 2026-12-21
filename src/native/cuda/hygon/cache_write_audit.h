#pragma once

#if defined(INFINI_OPS_ENABLE_HYGON_CACHE_WRITE_AUDIT)
#include <cuda_runtime.h>
#include <atomic>
#include <cstdlib>
namespace infini::ops::cache_write_audit {
inline std::atomic<unsigned long long*> device_counters[64]{};
inline unsigned long long* Counters(unsigned kind) {
  if (!std::getenv("INFINI_CACHE_WRITE_AUDIT")) return nullptr;
  int device = -1;
  if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) return nullptr;
  auto* counters = device_counters[device].load(std::memory_order_acquire);
  return counters ? counters + 2 * kind : nullptr;
}
}  // namespace infini::ops::cache_write_audit

extern "C" __attribute__((used, visibility("default"))) inline int
infini_hygon_cache_audit_register(int device, unsigned long long* counters) {
  if (device < 0 || device >= 64) return -1;
  infini::ops::cache_write_audit::device_counters[device].store(counters, std::memory_order_release);
  return 0;
}
#endif
