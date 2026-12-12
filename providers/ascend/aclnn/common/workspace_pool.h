#ifndef INFINIOPS_ASCEND_ACLNN_WORKSPACE_POOL_H_
#define INFINIOPS_ASCEND_ACLNN_WORKSPACE_POOL_H_

#include "acl/acl.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <dlfcn.h>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace infini::ops::ascend::aclnn::detail {

inline void check_workspace(aclError status, const char *operation) {
  if (status != ACL_SUCCESS)
    throw std::runtime_error(std::string(operation) + " failed: " + std::to_string(status));
}

struct WorkspaceArena {
  void *buf = nullptr;
  std::uint64_t capacity = 0;
};

// Older CANN releases can run ACLNN without exposing RI capture. Use the
// same optional ABI as InfiniRT's Ascend backend.
inline bool workspace_stream_capturing(aclrtStream stream) {
  // RI capture requires an explicit stream. CANN rejects a capture query
  // on the null handle used for eager submission to the default stream.
  if (!stream)
    return false;
  using GetInfo = aclError (*)(aclrtStream, int *, void **);
  static const auto get_info = [] {
    void *library = dlopen("libascendcl.so", RTLD_NOW | RTLD_NOLOAD);
    if (!library)
      return reinterpret_cast<GetInfo>(dlsym(RTLD_DEFAULT, "aclmdlRICaptureGetInfo"));
    auto symbol = reinterpret_cast<GetInfo>(dlsym(library, "aclmdlRICaptureGetInfo"));
    dlclose(library);
    return symbol;
  }();
  if (!get_info)
    return false;
  int status = 0;
  void *graph = nullptr;
  check_workspace(get_info(stream, &status, &graph), "query Ascend workspace capture");
  if (status == 0)
    return false;
  if (status == 1 && graph)
    return true;
  throw std::runtime_error("Ascend workspace capture is invalid");
}

template <bool KeepGenerations>
class WorkspacePool {
public:
  // A caller sharing a stream with other host threads must serialize
  // workspace acquisition together with submission, as for the old pool.
  WorkspaceArena &Ensure(aclrtStream stream, std::uint64_t needed,
                         const char *slot = "workspace") {
    // A zero-size operation has no arena to attach to a graph.
    if (needed == 0) {
      static thread_local WorkspaceArena empty;
      return empty;
    }

    aclrtContext context = nullptr;
    check_workspace(aclrtGetCurrentContext(&context), "read Ascend workspace context");
    if (!context)
      throw std::runtime_error("Ascend workspace requires a current context");
    const bool capturing = workspace_stream_capturing(stream);
    std::lock_guard<std::mutex> lock(mutex_);
    const auto key = std::make_tuple(reinterpret_cast<std::uintptr_t>(context),
                                     reinterpret_cast<std::uintptr_t>(stream), std::string(slot));
    if (capturing || capture_mode_) {
      const auto warm = entries_.find(key);
      if (warm == entries_.end() || warm->second.arena.capacity < needed)
        throw std::runtime_error("Ascend workspace must be warmed before capture");
      // Preserve the generation when a later eager call grows the slot.
      // Graph replay and eager use of the same slot must stay serialized,
      // as in the retained-workspace Tensor graph profile.
      warm->second.captured = true;
      return warm->second.arena;
    }
    auto &entry = entries_[key];
    if (entry.arena.capacity >= needed)
      return entry.arena;
    if (entry.unpublished) {
      check_workspace(aclrtFree(entry.unpublished), "release unpublished Ascend workspace");
      entry.unpublished = nullptr;
    }

    // Reserve the host bookkeeping before allocating device memory. The
    // pinned policy retains prior generations and keeps growth asynchronous.
    const bool retain = KeepGenerations || entry.captured;
    if (retain && entry.arena.buf)
      entry.retained.reserve(entry.retained.size() + 1);
    // Allocation, completion or retirement failure leaves the arena intact.
    const auto capacity = next_capacity(entry.arena.capacity, needed);
    void *replacement = nullptr;
    check_workspace(aclrtMalloc(&replacement, capacity, ACL_MEM_MALLOC_NORMAL_ONLY),
                    "allocate Ascend workspace");
    if (!replacement)
      throw std::runtime_error("Ascend workspace allocation returned null");

    if (entry.arena.buf) {
      if (retain) {
        entry.retained.push_back(entry.arena);
      } else {
        auto status = aclrtSynchronizeStream(stream);
        const char *operation = "synchronize Ascend workspace stream";
        if (status == ACL_SUCCESS) {
          status = aclrtFree(entry.arena.buf);
          operation = "release old Ascend workspace";
        }
        if (status != ACL_SUCCESS) {
          if (aclrtFree(replacement) != ACL_SUCCESS)
            entry.unpublished = replacement;
          check_workspace(status, operation);
        }
      }
    }

    entry.arena = {replacement, capacity};
    entry.captured = false;
    return entry.arena;
  }

  // Retained for the private frozen callers. Native RI state is checked
  // independently because not all callers use this flag.
  void set_capture_mode(bool capturing) {
    std::lock_guard<std::mutex> lock(mutex_);
    capture_mode_ = capturing;
  }

  ~WorkspacePool() {
    aclrtContext current = nullptr;
    if (entries_.empty() || aclrtGetCurrentContext(&current) != ACL_SUCCESS || !current)
      return;
    // Providers can outlive streams, including streams already destroyed
    // by an installed SDK consumer. Finish the active device once at
    // teardown instead of synchronizing stale stream handles.
    const auto status = aclrtSynchronizeDevice();
    if (status != ACL_SUCCESS) {
      report(status, "complete workspace device");
      return;
    }
    for (const auto &[key, entry] : entries_) {
      if (std::get<0>(key) != reinterpret_cast<std::uintptr_t>(current))
        continue;
      if (entry.unpublished)
        report(aclrtFree(entry.unpublished), "release unpublished workspace");
      for (const auto &arena : entry.retained)
        report(aclrtFree(arena.buf), "release retained workspace");
      if (entry.arena.buf)
        report(aclrtFree(entry.arena.buf), "release workspace");
    }
  }

private:
  static std::uint64_t next_capacity(std::uint64_t current, std::uint64_t needed) {
    const auto growth = current / 2;
    if (KeepGenerations && current <= std::numeric_limits<std::uint64_t>::max() - growth)
      return std::max(needed, current + growth);
    return needed;
  }

  static void report(aclError status, const char *operation) noexcept {
    if (status != ACL_SUCCESS)
      std::fprintf(stderr, "[InfiniOps] Could not %s (%d); deferring to CANN teardown.\n",
                   operation, static_cast<int>(status));
  }

  struct Entry {
    WorkspaceArena arena;
    std::vector<WorkspaceArena> retained;
    void *unpublished = nullptr;
    bool captured = false;
  };
  std::map<std::tuple<std::uintptr_t, std::uintptr_t, std::string>, Entry> entries_;
  std::mutex mutex_;
  bool capture_mode_ = false;
};

} // namespace infini::ops::ascend::aclnn::detail

#endif
