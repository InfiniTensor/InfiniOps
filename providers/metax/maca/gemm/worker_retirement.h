#pragma once

#include "../common/primary_handle.h"

#include <cstdlib>
#include <mutex>
#include <set>
#include <shared_mutex>
#include <type_traits>

namespace infini::ops::metax {

// A host pool can be older than MACA. Its workers' TLS destructors may then
// run after MACA has already released mcBLAS buffers. Retire the maps before
// that teardown, while still letting ordinary workers clean up on their own
// thread. PrimaryHandle restores the caller's context on cross-thread cleanup.
template <class Library> class WorkerRetirement {
  using Handles = std::remove_reference_t<decltype(worker_handles<Library>())>;
  struct State {
    std::shared_mutex lifetime;
    std::mutex membership;
    std::set<Handles *> workers;
    bool closed = false;
  };

  static State &state() {
    // Late TLS destructors still need the synchronization objects. No device
    // resources are kept in this process-lifetime bookkeeping object.
    static auto *value = new State;
    return *value;
  }

  static void close() {
    auto &s = state();
    std::unique_lock lock(s.lifetime);
    s.closed = true;
    for (auto *handles : s.workers) handles->clear();
    s.workers.clear();
  }

  struct Registration {
    // Construct the map first so this registration is destroyed before it.
    Handles &handles = worker_handles<Library>();

    Registration() {
      auto &s = state();
      std::lock_guard lock(s.membership);
      s.workers.insert(&handles);
    }

    ~Registration() {
      auto &s = state();
      std::shared_lock live(s.lifetime);
      {
        std::lock_guard lock(s.membership);
        s.workers.erase(&handles);
      }
      handles.clear();
    }
  };

public:
  static auto acquire() {
    auto &s = state();
    std::shared_lock live(s.lifetime);
    if (s.closed) throw std::runtime_error("MetaX GEMM is shutting down");
    static thread_local Registration worker;
    return live;
  }

  // Register after the first successful handle creation, so this callback
  // runs before the runtime and vendor library exit callbacks.
  static void install() {
    static const int status = std::atexit(close);
    if (status != 0)
      throw std::runtime_error("MetaX GEMM cannot register worker cleanup");
  }
};

} // namespace infini::ops::metax
