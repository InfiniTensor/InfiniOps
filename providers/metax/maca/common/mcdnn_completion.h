#pragma once

#include <mcr/mc_runtime.h>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>

namespace infini::ops::metax {
// A directly used Plan can be destroyed before the stream finishes. Only a
// successful record makes this event evidence for the current submission.
class McdnnCompletion {
 public:
  McdnnCompletion() = default;
  McdnnCompletion(const McdnnCompletion &) = delete;
  McdnnCompletion &operator=(const McdnnCompletion &) = delete;

  void begin() {
    if (!event_) {
      mcEvent_t created{};
      const auto status = mcEventCreateWithFlags(&created, mcEventDisableTiming);
      if (status != mcSuccess)
        throw std::runtime_error(std::string("mcDNN event create: ") + mcGetErrorString(status));
      event_ = created;
    }
    if (!pending_) return;
    // MACA forbids recording over a pending event on a reused plan.
    auto status = mcEventQuery(event_);
    if (status == mcErrorNotReady) status = mcEventSynchronize(event_);
    if (status != mcSuccess)
      throw std::runtime_error(std::string("mcDNN previous submission: ") + mcGetErrorString(status));
    pending_ = false;
  }

  static void drain_or_stop(mcStream_t stream, const char *where) noexcept {
    const auto status = mcStreamSynchronize(stream);
    if (status != mcSuccess) {
      std::fprintf(stderr, "%s: unable to drain mcDNN stream (%d)\n", where, int(status));
      std::terminate();
    }
  }

  void record(mcStream_t stream) {
    const auto status = mcEventRecord(event_, stream);
    if (status != mcSuccess) {
      drain_or_stop(stream, "mcDNN event record");
      throw std::runtime_error(std::string("mcDNN event record: ") + mcGetErrorString(status));
    }
    pending_ = true;
  }

  // The owning context must be current to touch a native event.
  void close(bool owner_available) noexcept {
    if (pending_ && (!owner_available || mcEventSynchronize(event_) != mcSuccess))
      std::terminate();
    pending_ = false;
    if (event_ && owner_available && mcEventDestroy(event_) != mcSuccess) std::terminate();
    event_ = nullptr;
  }

 private:
  mcEvent_t event_ = nullptr;
  bool pending_ = false;
};
} // namespace infini::ops::metax
