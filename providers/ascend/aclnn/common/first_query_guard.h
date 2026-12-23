#pragma once
#include <atomic>
#include <mutex>
#include <stdexcept>
#include <string>

namespace infini::ops::ascend::aclnn {
// One gate per provider family. Serialise only the first query of a new
// plan. A previously prepared plan only loads the failure flag.
class FirstQueryGuard {
 public:
  void check() const {
    if (disabled_.load(std::memory_order_acquire))
      throw std::runtime_error("ACLNN provider disabled after uncertain executor ownership; restart worker");
  }
  std::unique_lock<std::mutex> enter() {
    std::unique_lock<std::mutex> lock(mutex_);
    check();
    return lock;
  }

  // Called with enter() held, before any submission. These descriptors
  // contain metadata only. Neither destroy nor reuse an ambiguous handle.
  // Closing the gate bounds retention to one failed query per family.
  template<class... Descriptors>
  [[noreturn]] void retire(const char *operation, long long status, Descriptors &...descriptors) {
    disabled_.store(true, std::memory_order_release);
    (descriptors.release(), ...);
    throw std::runtime_error(std::string(operation) + " failed before submission: " +
                             std::to_string(status) + "; ACLNN provider disabled, restart worker");
  }

  // A successful query can be followed by a host-side preparation error
  // (e.g. an undersized reservation). Preserve that diagnostic, not status 0.
  template<class Descriptor>
  [[noreturn]] void retire_prepared(const char *reason, Descriptor &descriptor) {
    disabled_.store(true, std::memory_order_release);
    descriptor.release();
    throw std::runtime_error(std::string(reason) +
                             "; unsubmitted ACLNN executor retained, restart worker");
  }

  // The runtime may have consumed the executor. Keep its descriptors
  // until process exit and forbid resubmission on this worker.
  template<class Descriptor>
  [[noreturn]] void retire_submission(const char *operation, int status, Descriptor &descriptor) {
    disabled_.store(true, std::memory_order_release);
    descriptor.release();
    throw std::runtime_error(std::string(operation) + " returned " + std::to_string(status) +
                             "; uncertain ownership, restart worker");
  }

 private:
  std::mutex mutex_;
  std::atomic<bool> disabled_{false};
};
} // namespace infini::ops::ascend::aclnn
