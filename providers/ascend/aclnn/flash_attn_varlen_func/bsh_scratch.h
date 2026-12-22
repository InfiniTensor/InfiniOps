#pragma once

#include <acl/acl.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace infini::ops::ascend::bsh {

inline void check(aclError status, const char *operation) {
  if (status != ACL_SUCCESS) {
    const auto *detail = aclGetRecentErrMsg();
    throw std::runtime_error(std::string(operation) + " failed (" +
                             std::to_string(status) + ")" +
                             (detail ? std::string(": ") + detail : std::string{}));
  }
}

enum class Slot : std::size_t { Q, K, V, Output, Mask, Attention, RowCopy, TrainingMax, TrainingSum, TrainingLog, TrainingLse, TrainingMask, TrainingDummy, TrainingWorkspace, Count };

class ContextScope {
public:
  explicit ContextScope(aclrtContext owner) {
    check(aclrtGetCurrentContext(&previous_), "read BSH submitter context");
    if (owner != previous_) {
      check(aclrtSetCurrentContext(owner), "enter BSH scratch context");
      switched_ = true;
    }
  }
  ContextScope(const ContextScope &) = delete;
  ContextScope &operator=(const ContextScope &) = delete;
  ~ContextScope() {
    if (switched_)
      aclrtSetCurrentContext(previous_);
  }
  void restore() {
    if (switched_) {
      check(aclrtSetCurrentContext(previous_), "restore BSH submitter context");
      switched_ = false;
    }
  }

private:
  aclrtContext previous_ = nullptr;
  bool switched_ = false;
};

class DeviceScratch {
  enum class State { Idle, Leased, Pending, Unusable };
  struct Buffer {
    void *data = nullptr;
    std::size_t bytes = 0;
  };
  struct Arena {
    aclrtEvent done = nullptr;
    State state = State::Idle;
    std::array<Buffer, static_cast<std::size_t>(Slot::Count)> slots{};
    std::vector<void *> superseded;
    bool mask_uploaded = false;
    int64_t training_mask_side = 0;
  };

public:
  class Lease {
  public:
    Lease(DeviceScratch &pool, Arena &arena, aclrtStream stream)
        : pool_(pool), arena_(arena), stream_(stream) {}
    Lease(const Lease &) = delete;
    Lease &operator=(const Lease &) = delete;
    ~Lease() {
      if (active_)
        finish_submission();
    }

    void *get(Slot name, std::size_t bytes) {
      if (!bytes)
        return nullptr;
      auto &slot = arena_.slots[static_cast<std::size_t>(name)];
      if (bytes <= slot.bytes)
        return slot.data;
      // Earlier row copies in this lease can still use the old allocation.
      if (slot.data)
        arena_.superseded.reserve(arena_.superseded.size() + 1);
      ContextScope owner(pool_.owner_);
      void *buffer = nullptr;
      check(aclrtMalloc(&buffer, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate BSH scratch");
      if (!buffer)
        throw std::bad_alloc();
      if (slot.data)
        arena_.superseded.push_back(slot.data);
      slot = {buffer, bytes};
      if (name == Slot::Mask)
        arena_.mask_uploaded = false;
      if (name == Slot::TrainingMask)
        arena_.training_mask_side = 0;
      owner.restore();
      return slot.data;
    }

    void *mask(const void *source, std::size_t bytes) {
      auto *buffer = get(Slot::Mask, bytes);
      if (!arena_.mask_uploaded) {
        check(aclrtMemcpy(buffer, bytes, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE),
              "upload CANN 8.2 attention mask");
        arena_.mask_uploaded = true;
      }
      return buffer;
    }

    void *training_mask(int64_t side) {
      auto bytes = std::size_t(side) * std::size_t(side);
      auto *buffer = get(Slot::TrainingMask, bytes);
      if (arena_.training_mask_side != side) {
        std::vector<uint8_t> host(bytes);
        for (int64_t row = 0; row < side; ++row)
          std::fill(host.begin() + row * side + row + 1, host.begin() + (row + 1) * side, uint8_t{1});
        check(aclrtMemcpy(buffer, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE),
              "upload CANN training attention mask");
        arena_.training_mask_side = side;
      }
      return buffer;
    }

    void finish() { check(finish_submission(), "record BSH scratch completion"); }

  private:
    aclError finish_submission() noexcept {
      active_ = false;
      const auto status = aclrtRecordEvent(arena_.done, stream_);
      // If recording fails, only a successful drain allows reuse. There is
      // no retry of the operation that might already have written output.
      const auto state = status == ACL_SUCCESS ? State::Pending :
          (aclrtSynchronizeStream(stream_) == ACL_SUCCESS ? State::Idle : State::Unusable);
      const std::lock_guard<std::mutex> lock(pool_.mutex_);
      arena_.state = state;
      return status;
    }

    DeviceScratch &pool_;
    Arena &arena_;
    aclrtStream stream_;
    bool active_ = true;
  };

  explicit DeviceScratch(int32_t ordinal) {
    aclrtContext submitter = nullptr;
    check(aclrtGetCurrentContext(&submitter), "read BSH submitter context");
    check(aclrtCreateContext(&owner_, ordinal), "create BSH scratch context");
    const auto status = aclrtSetCurrentContext(submitter);
    if (status != ACL_SUCCESS) {
      aclrtDestroyContext(owner_);
      check(status, "restore BSH submitter context after creation");
    }
  }
  DeviceScratch(const DeviceScratch &) = delete;
  DeviceScratch &operator=(const DeviceScratch &) = delete;

  ~DeviceScratch() {
    aclrtContext previous = nullptr;
    aclrtGetCurrentContext(&previous);
    if (aclrtSetCurrentContext(owner_) != ACL_SUCCESS)
      return; // CANN may already have finalized its contexts.
    for (auto &arena : arenas_) {
      if (arena->state == State::Leased || arena->state == State::Unusable)
        continue;
      if (arena->state == State::Pending && aclrtSynchronizeEvent(arena->done) != ACL_SUCCESS)
        continue;
      for (auto *pointer : arena->superseded)
        aclrtFree(pointer);
      for (const auto &slot : arena->slots)
        if (slot.data)
          aclrtFree(slot.data);
      aclrtDestroyEvent(arena->done);
    }
    aclrtDestroyContext(owner_);
    if (previous && previous != owner_)
      aclrtSetCurrentContext(previous);
  }

  Lease borrow(aclrtStream stream) {
    const std::lock_guard<std::mutex> lock(mutex_);
    Arena *available = nullptr;
    for (auto it = arenas_.begin(); it != arenas_.end();) {
      auto &arena = **it;
      if (arena.state == State::Pending) {
        aclrtEventRecordedStatus recorded{};
        check(aclrtQueryEventStatus(arena.done, &recorded), "query BSH scratch completion");
        if (recorded == ACL_EVENT_RECORDED_STATUS_COMPLETE)
          arena.state = State::Idle;
      }
      if (arena.state != State::Idle) {
        ++it;
        continue;
      }
      // Keep one warm arena and release completed surplus after a burst.
      if (available) {
        ContextScope context(owner_);
        release_buffers(arena);
        check(aclrtDestroyEvent(arena.done), "release BSH scratch event");
        it = arenas_.erase(it);
        context.restore();
      } else {
        available = &arena;
        ++it;
      }
    }
    if (!available) {
      auto arena = std::make_unique<Arena>();
      arenas_.reserve(arenas_.size() + 1);
      ContextScope context(owner_);
      // Reserve the synchronization event during arena creation. On CANN 8.2
      // the default event can acquire resources on the submission path.
      check(aclrtCreateEventWithFlag(&arena->done, ACL_EVENT_SYNC),
            "create BSH scratch event");
      available = arena.get();
      arenas_.push_back(std::move(arena));
      context.restore();
    } else if (!available->superseded.empty()) {
      ContextScope context(owner_);
      release_superseded(*available);
      context.restore();
    }
    available->state = State::Leased;
    return Lease(*this, *available, stream);
  }

private:
  static void release_superseded(Arena &arena) {
    while (!arena.superseded.empty()) {
      check(aclrtFree(arena.superseded.back()), "release superseded BSH scratch");
      arena.superseded.pop_back();
    }
  }

  static void release_buffers(Arena &arena) {
    release_superseded(arena);
    for (auto &slot : arena.slots) {
      if (slot.data) {
        check(aclrtFree(slot.data), "release idle BSH scratch");
        slot = {};
      }
    }
    arena.mask_uploaded = false;
    arena.training_mask_side = 0;
  }

  aclrtContext owner_ = nullptr;
  std::mutex mutex_;
  std::vector<std::unique_ptr<Arena>> arenas_;
};

inline DeviceScratch::Lease borrow_scratch(int32_t ordinal, aclrtStream stream) {
  static std::mutex mutex;
  static std::map<int32_t, std::unique_ptr<DeviceScratch>> devices;
  DeviceScratch *pool = nullptr;
  {
    const std::lock_guard<std::mutex> lock(mutex);
    auto &entry = devices[ordinal];
    if (!entry)
      entry = std::make_unique<DeviceScratch>(ordinal);
    pool = entry.get();
  }
  return pool->borrow(stream);
}

} // namespace infini::ops::ascend::bsh
