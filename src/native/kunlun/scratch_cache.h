#ifndef INFINI_OPS_KUNLUN_SCRATCH_CACHE_H_
#define INFINI_OPS_KUNLUN_SCRATCH_CACHE_H_

#include <xpu/runtime.h>

#include <cstddef>
#include <map>

#include "native/kunlun/runtime_.h"

namespace infini::ops {
namespace kunlun_scratch {

// Per-stream device scratch arena, keyed by the owning XPUStream within the
// calling thread (the map itself is thread_local, so the effective key is
// thread x stream). A thread_local raw pointer would share one buffer
// across every stream the thread drives: stream B could zero or overwrite
// the arena while stream A's queued kernels are still reading it (the gemm
// f32-workspace race the committor flagged). Same-stream reuse is safe —
// submissions on one stream execute in order.
//
// `tag` separates concurrent live buffers WITHIN one call on the same
// stream (e.g. gemm's workspace vs a caller-visible temp): Acquire returns
// disjoint allocations for distinct tags — a single-buffer arena would
// free/overwrite the first buffer when the second Acquire grows past it.
// Buffers with the same tag are by-definition sequential uses of one slot.
//
// Acquire returns a buffer of at least `bytes` that stays valid until this
// (thread, stream, tag) slot grows past its capacity (the old block is
// drained with xpu_wait BEFORE xpu_free — the P800 reclaims without an
// implicit fence) or the thread exits. It is NOT a cross-stream sync
// primitive: callers relying on ordering against another stream must fence
// themselves. Returns nullptr on allocation failure; callers report.
inline void* Acquire(void* stream, std::size_t bytes, const char* tag) {
  struct Arena {
    void* ptr = nullptr;
    std::size_t cap = 0;
  };
  static thread_local std::map<std::pair<void*, const char*>, Arena> arenas;
  Arena& arena = arenas[{stream, tag}];
  if (arena.cap >= bytes && arena.ptr != nullptr) {
    return arena.ptr;
  }
  auto* xpu_stream = static_cast<XPUStream>(stream);
  if (arena.ptr != nullptr) {
    // Drain before freeing: queued kernels on this stream may still read
    // the old block (xpu_free has no fence of its own — measured).
    xpu_wait(xpu_stream);
    xpu_free(arena.ptr);
    arena.ptr = nullptr;
    arena.cap = 0;
  }
  void* raw = nullptr;
  if (xpu_malloc(&raw, bytes) != 0) {
    return nullptr;
  }
  arena.ptr = raw;
  arena.cap = bytes;
  return raw;
}

}  // namespace kunlun_scratch
}  // namespace infini::ops

#endif  // INFINI_OPS_KUNLUN_SCRATCH_CACHE_H_
