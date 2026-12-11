#pragma once

#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>

namespace infini::ops::hygon {
template <class Backend> struct FrozenGemmHandle {
  static typename Backend::BlasHandle get() {
    thread_local typename Backend::BlasHandle handle = [] {
      typename Backend::BlasHandle created{};
      const auto status = Backend::BlasCreate(&created);
      if (status != Backend::kBlasSuccess || !created) {
        if (created)
          Backend::BlasDestroy(created);
        throw std::runtime_error("creating GEMM BLAS handle failed: " +
                                 std::to_string(static_cast<int>(status)));
      }
      return created;
    }();
    return handle;
  }
};

// The worker must keep one native context per ordinal alive for the pool's lifetime.
// Multi-context ownership requires a DTK-specific implementation and qualification.
template <class Backend> class GemmHandlePool {
  using RawHandle = typename Backend::BlasHandle;

  struct Owner {
    explicit Owner(int device) : device(device) {
      const auto status = Backend::BlasCreate(&handle);
      if (status != 0 || !handle) {
        if (handle)
          report(Backend::BlasDestroy(handle), "clean up failed creation");
        throw std::runtime_error("creating GEMM BLAS handle failed: " +
                                 std::to_string(static_cast<int>(status)));
      }
    }
    ~Owner() noexcept {
      int previous = -1;
      const auto query = Backend::GetDevice(&previous);
      if (query != Backend::kSuccess) {
        report(query, "read current device");
        return;
      }
      if (previous != device) {
        const auto select = Backend::SetDevice(device);
        if (select != Backend::kSuccess) {
          report(select, "select owning device");
          return;
        }
      }
      report(Backend::BlasDestroy(handle), "destroy handle");
      if (previous != device)
        report(Backend::SetDevice(previous), "restore previous device");
    }
    Owner(const Owner &) = delete;
    Owner &operator=(const Owner &) = delete;
    int device;
    RawHandle handle{};
  };

  template <class Status>
  static void report(Status status, const char *action) noexcept {
    if (status != 0)
      std::fprintf(stderr, "InfiniOps GEMM BLAS: %s failed (%d)\n", action,
                   static_cast<int>(status));
  }

public:
  RawHandle get(int device) {
    int current = -1;
    if (Backend::GetDevice(&current) != Backend::kSuccess || current != device)
      throw std::invalid_argument("GEMM requires its owning device");
    return handles_.try_emplace(device, device).first->second.handle;
  }

private:
  std::map<int, Owner> handles_;
};
} // namespace infini::ops::hygon
